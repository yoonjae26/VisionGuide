"""Obstacle detection (YOLO11, spec §4.3) with left/ahead/right position and optional metric distance."""
from __future__ import annotations

from typing import Optional

import numpy as np

from navigation.safety_engine import Obstacle

# COCO classes relevant to walking safety (spec §3.2 A). Others are ignored.
COCO_SAFETY = {
    "person", "bicycle", "motorcycle", "car", "bus", "truck", "chair", "bench", "backpack",
    "handbag", "suitcase", "potted plant", "traffic light", "stop sign", "fire hydrant",
    "dining table", "dog", "umbrella", "couch", "parking meter", "bed", "toilet", "tv",
}
DOOR_CLASSES = {"door", "glass_door", "elevator"}


class ObstacleDetector:
    def __init__(self, weights: str = "yolo11n.pt", device: str = "cuda:0", conf: float = 0.3,
                 imgsz: int = 640, half: bool = True, keep: Optional[set] = None):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.device, self.conf, self.imgsz, self.half = device, conf, imgsz, half
        names = self.model.names
        self.keep = keep if keep is not None else (
            COCO_SAFETY if "dining table" in names.values() else set(names.values()))

    def __call__(self, rgb: np.ndarray, depth_m: Optional[np.ndarray] = None,
                 depth_is_metric: bool = False, corridor: Optional[np.ndarray] = None):
        h, w = rgb.shape[:2]
        r = self.model.predict(rgb[..., ::-1], imgsz=self.imgsz, conf=self.conf, device=self.device,
                               half=self.half, verbose=False)[0]
        obstacles, doors = [], []
        if r.boxes is None:
            return obstacles, doors
        xyxy = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        clss = r.boxes.cls.cpu().numpy().astype(int)
        for (x1, y1, x2, y2), c, k in zip(xyxy, confs, clss):
            name = self.model.names[k]
            if name not in self.keep and name not in DOOR_CLASSES:
                continue
            cx = (x1 + x2) / 2 / w
            position = "LEFT" if cx < 0.36 else "RIGHT" if cx > 0.64 else "AHEAD"
            dist = None
            if depth_m is not None and depth_is_metric:
                dist = box_depth(depth_m, x1, y1, x2, y2)
            in_path = False
            if corridor is not None:
                yb = int(min(y2, h - 1))
                band = corridor[max(0, yb - 10):yb + 1, int(x1):int(x2) + 1]
                in_path = bool(band.size and band.mean() > 0.2)
            o = Obstacle(name, (x1 / w, y1 / h, x2 / w, y2 / h), float(c), position,
                         dist, dist is not None, in_path)
            (doors if name in DOOR_CLASSES else obstacles).append(o)
        return obstacles, doors


def box_depth(depth: np.ndarray, x1, y1, x2, y2) -> Optional[float]:
    """Robust distance: 20th percentile of valid depth in the central part of the box."""
    h, w = depth.shape
    bx1, bx2 = int(x1 + 0.25 * (x2 - x1)), int(x2 - 0.25 * (x2 - x1))
    by1, by2 = int(y1 + 0.25 * (y2 - y1)), int(y2 - 0.1 * (y2 - y1))
    patch = depth[max(0, by1):min(h, by2 + 1), max(0, bx1):min(w, bx2 + 1)]
    v = patch[np.isfinite(patch) & (patch > 0.1)]
    if v.size < 20:
        return None
    return float(np.percentile(v, 20))
