"""End-to-end perception pipeline (spec §10.1).

frame → [detection, segmentation, stairs, depth(adaptive)] → path alignment → safety engine
      → event JSON → Korean guidance (template; LLM optional and never for critical events).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
import yaml

from language.event_schema import now_ms
from language.guidance import GuidanceGenerator
from navigation.path_alignment import PathAligner, PathAlignmentConfig
from navigation.safety_engine import PerceptionFrame, SafetyConfig, SafetyEngine


@dataclass
class PipelineConfig:
    device: str = "cuda:0"
    detector_weights: str = "yolo11n.pt"
    segmenter_model: str = "nvidia/segformer-b0-finetuned-ade-512-512"
    depth_model: Optional[str] = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
    stair_weights: Optional[str] = None
    depth_every_n: int = 2                # adaptive frequency: run depth every N frames
    # Monocular "metric" depth is an estimate. Until validated against campus ground truth
    # (tape / LiDAR), distances from it are not spoken (spec §0, §17 rules).
    speak_mono_depth_distance: bool = False
    use_llm: bool = False
    # navigator = human-guide speech policy (navigation/guidance_director.py); events = raw safety announces
    guidance_mode: str = "navigator"
    llm_model: Optional[str] = None
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str) -> "PipelineConfig":
        with open(path, encoding="utf-8") as f:
            d = yaml.safe_load(f) or {}
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)


def camera_blocked(rgb: np.ndarray) -> bool:
    """Very dark, or almost no texture (lens covered / pointing at a wall at 5 cm)."""
    g = cv2.cvtColor(cv2.resize(rgb, (160, 120)), cv2.COLOR_RGB2GRAY)
    return bool(g.mean() < 18 or cv2.Laplacian(g, cv2.CV_32F).var() < 4.0)


class VisionGuidePipeline:
    def __init__(self, cfg: PipelineConfig):
        from inference.depth_estimator import MetricDepthEstimator
        from inference.detector import ObstacleDetector
        from inference.segmenter import PathSegmenter
        from inference.stair_detector import StairDetector

        self.cfg = cfg
        dev = cfg.device
        self.detector = ObstacleDetector(cfg.detector_weights, device=dev)
        self.segmenter = PathSegmenter(cfg.segmenter_model, device=dev)
        self.depth = MetricDepthEstimator(cfg.depth_model, device=dev) if cfg.depth_model else None
        self.stairs = StairDetector(cfg.stair_weights, device=dev)
        self.aligner = PathAligner(PathAlignmentConfig())
        self.safety = SafetyEngine(SafetyConfig())
        from navigation.guidance_director import GuidanceDirector
        self.director = GuidanceDirector()
        self.guidance = GuidanceGenerator(use_llm=cfg.use_llm, llm_model=cfg.llm_model)
        self._n = 0
        self._last_depth = None

    def process(self, rgb: np.ndarray, frame_id: int, timestamp_ms: Optional[int] = None,
                device_depth: Optional[np.ndarray] = None, device_depth_conf: Optional[np.ndarray] = None,
                K: Optional[np.ndarray] = None, gravity: Optional[np.ndarray] = None,
                localization: Optional[dict] = None, route_status: Optional[str] = None,
                motion: Optional[dict] = None) -> dict:
        t0 = time.perf_counter()
        self._motion = motion  # {"moving", "speed_mps"} from the ARKit pose, None if unknown
        ts = timestamp_ms or now_ms()
        timings = {}
        self._n += 1

        blocked = camera_blocked(rgb)
        if blocked:
            pf = PerceptionFrame(frame_id, ts, camera_blocked=True)
            return self._finish(pf, ts, t0, timings, {}, None, None, None)

        t = time.perf_counter()
        seg = self.segmenter(rgb)
        timings["segmentation_ms"] = _ms(t)

        # depth (device LiDAR preferred; model at adaptive frequency)
        depth = None
        t = time.perf_counter()
        if device_depth is not None and self.depth is not None:
            depth = self.depth(rgb, device_depth, device_depth_conf)
        elif self.depth is not None and (self._n % self.cfg.depth_every_n == 1 or self._last_depth is None):
            depth = self.depth(rgb)
        elif self._last_depth is not None:
            depth = self._last_depth
        self._last_depth = depth
        timings["depth_ms"] = _ms(t)

        depth_valid = bool(depth is not None and depth["valid_ratio"] > 0.3)
        spoken_metric = depth_valid and (depth["source"] == "device_lidar" or self.cfg.speak_mono_depth_distance)

        t = time.perf_counter()
        align = self.aligner(seg["walkable"], seg["walkable_prob"])
        timings["path_ms"] = _ms(t)

        t = time.perf_counter()
        obstacles, doors = self.detector(rgb, depth["depth"] if depth else None, spoken_metric,
                                         align.corridor_mask)
        timings["detection_ms"] = _ms(t)

        t = time.perf_counter()
        st = self.stairs(rgb, seg["stairs_frac_lower"],
                         depth["depth"] if depth else None, depth["valid"] if depth else None,
                         spoken_metric, K, gravity)
        timings["stairs_ms"] = _ms(t)

        loc_ok = None if not localization or not localization.get("active") else bool(localization.get("ok"))
        pf = PerceptionFrame(frame_id, ts, align.status, align.confidence, align.narrowing, obstacles,
                             st.state, depth_valid=spoken_metric, depth_is_metric=spoken_metric,
                             localization_ok=loc_ok, route_status=route_status, doors=doors)
        return self._finish(pf, ts, t0, timings, seg, align, st, depth)

    def _finish(self, pf, ts, t0, timings, seg, align, st, depth) -> dict:
        t = time.perf_counter()
        dec = self.safety.step(pf, t_now_ms=ts)
        timings["safety_ms"] = _ms(t)
        ann = dec["announce"]
        if self.cfg.guidance_mode == "navigator":
            ann = self.director.step(dec["active"], ts, getattr(self, "_motion", None))
        guidance = None
        if ann is not None:
            text, src = self.guidance(ann)
            if self.cfg.guidance_mode == "navigator":
                self.director.note_spoken(ts, text)
            guidance = {"event_type": ann.event_type.value, "text": text, "source": src,
                        "urgency": ann.urgency.value, "requires_stop": ann.requires_stop,
                        "event": ann.to_dict()}
        out = {
            "frame_id": pf.frame_id, "timestamp_ms": ts, "processing_ms": _ms(t0), "timings": timings,
            "camera_blocked": pf.camera_blocked,
            "path": align.to_dict() if align else None,
            "obstacles": [o.to_dict() for o in pf.obstacles],
            "stairs": (st.state.to_dict() | {"edges": [e.to_dict() for e in st.edges],
                                             "riser_height_m": st.riser_height_m,
                                             "direction_evidence": st.direction_evidence}) if st else None,
            "depth": None if depth is None else {"source": depth["source"],
                                                 "valid_ratio": round(depth["valid_ratio"], 3),
                                                 "distances_spoken": pf.depth_is_metric},
            "active_events": [e.to_dict() for e in dec["active"]],
            "guidance": guidance,
            "cue": self.director.cue if self.cfg.guidance_mode == "navigator" else None,
        }
        out = to_jsonable(out)
        out["_seg_classes"] = seg.get("classes") if seg else None  # for overlays; stripped by server
        return out


def to_jsonable(o):
    """Recursively convert numpy scalars/arrays and tuples to plain JSON types."""
    if isinstance(o, dict):
        return {k: to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def _ms(t):
    return round((time.perf_counter() - t) * 1000, 1)
