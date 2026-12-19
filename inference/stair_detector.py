"""Stair recognition & geometry (spec §4.4).

Stage 1  presence     : fused from (a) stair-edge detector, (b) segmentation 'stairs' class,
                        (c) optional stair/flat classifier (StairNet-based, when available).
Stage 2  boundary     : YOLO-pose model, one instance per stair edge line, 2 keypoints
                        (endpoints), classes {0: convex (nosing), 1: concave (inner corner)}.
Stage 3  geometry     : per-edge metric depth → 3D points (needs intrinsics), gravity-aligned
                        height via camera pose/gravity vector; riser height estimate.
Stage 4  direction    : UP / DOWN / UNKNOWN from 3D height-vs-distance trend (primary,
                        requires depth + gravity) and convex/concave visibility (weak cue).
                        Image position alone is never used (§4.4 Stage 4).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from inference.temporal_fusion import EMA, MajorityVote
from navigation.safety_engine import StairState


@dataclass
class StairEdge:
    p1: tuple[float, float]  # pixel coords
    p2: tuple[float, float]
    cls: int                 # 0 convex, 1 concave
    conf: float
    depth_m: Optional[float] = None
    point3d: Optional[np.ndarray] = None  # gravity-aligned: [x right, y up, z forward] metres

    def to_dict(self):
        return {"p1": [round(self.p1[0], 1), round(self.p1[1], 1)],
                "p2": [round(self.p2[0], 1), round(self.p2[1], 1)],
                "type": "convex" if self.cls == 0 else "concave", "conf": round(self.conf, 3),
                "depth_m": None if self.depth_m is None else round(self.depth_m, 2)}


@dataclass
class StairConfig:
    edge_conf: float = 0.35
    min_edges: int = 2
    presence_on: float = 0.55
    dir_min_edges_3d: int = 3
    dir_slope_thresh: float = 0.25   # |dh/dz| (m per m) needed to call a direction
    dir_vote_window: int = 7
    dir_vote_ratio: float = 0.6
    riser_min_m: float = 0.08
    riser_max_m: float = 0.25


@dataclass
class StairResult:
    state: StairState
    edges: list[StairEdge] = field(default_factory=list)
    riser_height_m: Optional[float] = None
    direction_raw: str = "UNKNOWN"
    direction_evidence: dict = field(default_factory=dict)


class StairDetector:
    def __init__(self, weights: Optional[str], device: str = "cuda:0", imgsz: int = 640,
                 cfg: StairConfig | None = None, classifier=None):
        self.cfg = cfg or StairConfig()
        self.model = None
        if weights:
            from ultralytics import YOLO
            self.model = YOLO(weights)
        self.device, self.imgsz = device, imgsz
        self.classifier = classifier  # callable(rgb) -> P(stairs) or None
        self.presence_ema = EMA(0.35)
        self.dir_vote = MajorityVote(self.cfg.dir_vote_window, self.cfg.dir_vote_ratio)
        self.present_hist: list[bool] = []

    # ---------------------------------------------------------------- stage 2
    def detect_edges(self, rgb: np.ndarray) -> list[StairEdge]:
        if self.model is None:
            return []
        r = self.model.predict(rgb[..., ::-1], imgsz=self.imgsz, conf=self.cfg.edge_conf,
                               device=self.device, half=True, verbose=False)[0]
        if r.keypoints is None or r.boxes is None or len(r.boxes) == 0:
            return []
        kp = r.keypoints.xy.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        conf = r.boxes.conf.cpu().numpy()
        return [StairEdge(tuple(k[0]), tuple(k[1]), int(c), float(s)) for k, c, s in zip(kp, cls, conf)]

    # ---------------------------------------------------------------- stage 3
    @staticmethod
    def lift_edges(edges: list[StairEdge], depth: np.ndarray, valid: np.ndarray,
                   K: Optional[np.ndarray], gravity: Optional[np.ndarray]) -> None:
        """Fill depth_m and (if K and gravity) gravity-aligned 3D midpoint per edge.

        gravity: unit vector of gravity in camera coords (x right, y down, z forward),
        e.g. from ARKit/CoreMotion. Without it, heights are not gravity-aligned → not set.
        """
        h, w = depth.shape
        for e in edges:
            n = 15
            xs = np.linspace(e.p1[0], e.p2[0], n)
            ys = np.linspace(e.p1[1], e.p2[1], n)
            vals = []
            for x, y in zip(xs[2:-2], ys[2:-2]):
                xi, yi = int(np.clip(x, 0, w - 1)), int(np.clip(y, 0, h - 1))
                y0, y1 = max(0, yi - 2), min(h, yi + 3)
                x0, x1 = max(0, xi - 2), min(w, xi + 3)
                p, m = depth[y0:y1, x0:x1], valid[y0:y1, x0:x1]
                if m.any():
                    vals.append(np.median(p[m]))
            if len(vals) < 4:
                continue
            z = float(np.median(vals))
            e.depth_m = z
            if K is not None and gravity is not None:
                u = (e.p1[0] + e.p2[0]) / 2
                v = (e.p1[1] + e.p2[1]) / 2
                X = (u - K[0, 2]) * z / K[0, 0]
                Y = (v - K[1, 2]) * z / K[1, 1]
                pc = np.array([X, Y, z])
                g = gravity / (np.linalg.norm(gravity) + 1e-9)
                up = -g
                height = float(pc @ up)
                fwd = pc - height * up
                e.point3d = np.array([X, height, float(np.linalg.norm(fwd))])

    # ---------------------------------------------------------------- stage 4
    def direction_from_geometry(self, edges: list[StairEdge]) -> tuple[str, float, dict]:
        pts = [e.point3d for e in edges if e.point3d is not None]
        ev: dict = {"n3d": len(pts)}
        if len(pts) < self.cfg.dir_min_edges_3d:
            return "UNKNOWN", 0.0, ev
        P = np.stack(pts)
        z, hgt = P[:, 2], P[:, 1]
        if np.ptp(z) < 0.3:
            return "UNKNOWN", 0.0, ev
        slope, _ = np.polyfit(z, hgt, 1)
        resid = hgt - np.polyval([slope, _], z)
        r2 = 1 - resid.var() / (hgt.var() + 1e-9)
        ev.update(slope=round(float(slope), 3), r2=round(float(r2), 3))
        if abs(slope) < self.cfg.dir_slope_thresh or r2 < 0.6:
            return "UNKNOWN", 0.0, ev
        conf = float(min(1.0, abs(slope) / 0.6) * r2)
        return ("UP" if slope > 0 else "DOWN"), conf, ev

    @staticmethod
    def direction_cue_convex_concave(edges: list[StairEdge]) -> tuple[str, float]:
        """Weak cue: looking down a staircase hides risers → concave edges rarely visible.
        Looking up, risers are visible → convex and concave alternate. Never used alone
        to *announce* a direction; only to support geometry."""
        n_cv = sum(e.cls == 0 for e in edges)
        n_cc = sum(e.cls == 1 for e in edges)
        if n_cv + n_cc < 3:
            return "UNKNOWN", 0.0
        ratio = n_cc / (n_cv + n_cc)
        if ratio < 0.12:
            return "DOWN", 0.5
        if ratio > 0.3:
            return "UP", 0.5
        return "UNKNOWN", 0.0

    def riser_height(self, edges: list[StairEdge]) -> Optional[float]:
        pts = sorted([e.point3d for e in edges if e.point3d is not None and e.cls == 0], key=lambda p: p[2])
        if len(pts) < 2:
            return None
        dh = np.abs(np.diff([p[1] for p in pts]))
        dh = dh[(dh > self.cfg.riser_min_m) & (dh < self.cfg.riser_max_m)]
        return float(np.median(dh)) if dh.size else None

    # ---------------------------------------------------------------- full step
    def __call__(self, rgb: np.ndarray, seg_stairs_frac: float = 0.0,
                 depth: Optional[np.ndarray] = None, depth_valid: Optional[np.ndarray] = None,
                 depth_is_metric: bool = False, K: Optional[np.ndarray] = None,
                 gravity: Optional[np.ndarray] = None) -> StairResult:
        c = self.cfg
        edges = self.detect_edges(rgb)
        edge_score = min(1.0, sum(e.conf for e in edges) / 3.0) if len(edges) >= c.min_edges else 0.0
        cls_p = self.classifier(rgb) if self.classifier else None
        seg_score = min(1.0, seg_stairs_frac / 0.08)
        parts = [edge_score, seg_score] + ([cls_p] if cls_p is not None else [])
        raw = max(edge_score, 0.6 * seg_score + 0.4 * edge_score, cls_p or 0.0)
        p = self.presence_ema(raw)

        self.present_hist = (self.present_hist + [p >= c.presence_on])[-6:]
        detected = sum(self.present_hist) >= 3

        dist, riser, dir_raw, dconf, evd = None, None, "UNKNOWN", 0.0, {}
        if edges and depth is not None and depth_valid is not None:
            self.lift_edges(edges, depth, depth_valid, K, gravity)
            ds = [e.depth_m for e in edges if e.depth_m is not None]
            if ds and depth_is_metric:
                dist = float(min(ds))
            if gravity is not None and K is not None and depth_is_metric:
                dir_raw, dconf, evd = self.direction_from_geometry(edges)
                riser = self.riser_height(edges)
        cue, cue_conf = self.direction_cue_convex_concave(edges)
        evd["convex_concave_cue"] = cue
        # cue may only *reduce* confidence when it disagrees with geometry
        if dir_raw != "UNKNOWN" and cue != "UNKNOWN" and cue != dir_raw:
            dconf *= 0.5
        label = dir_raw if dconf >= 0.5 else "UNKNOWN"
        if not detected:
            self.dir_vote.reset()
            direction = "UNKNOWN"
        else:
            direction = self.dir_vote(label)

        state = StairState(present_prob=float(p), detected=detected, direction=direction,
                           direction_conf=float(dconf) if direction != "UNKNOWN" else 0.0,
                           distance_m=dist, distance_is_metric=dist is not None,
                           num_edges=len(edges))
        evd["presence_parts"] = [round(float(x), 3) for x in parts]
        return StairResult(state, edges, riser, dir_raw, evd)
