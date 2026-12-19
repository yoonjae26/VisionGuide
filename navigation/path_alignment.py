"""Local walkable-area guidance (spec §4.2 post-processing, §5.1).

Answers only: "which side of the camera view is walkable?" — never "is this the
right route to the destination" (that is route_graph / localization).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np


@dataclass
class PathAlignmentConfig:
    roi_top: float = 0.45          # analyse rows below this fraction of image height
    min_area_frac: float = 0.03    # corridor must cover >= this fraction of ROI
    morph_kernel: int = 7
    center_tol: float = 0.12       # |offset| below this (fraction of width) = centered
    min_confidence: float = 0.55   # mean walkable prob inside corridor
    narrowing_ratio: float = 0.55  # far width / near width below this → narrowing
    ema_alpha: float = 0.4


@dataclass
class PathAlignmentResult:
    status: str                    # CENTERED / MOVE_LEFT / MOVE_RIGHT / LOST / UNCERTAIN
    offset: Optional[float]        # signed, fraction of width; + = corridor is to the right
    confidence: float
    narrowing: bool = False
    centerline: list = field(default_factory=list)  # [(x, y)] in pixels
    left_edge: list = field(default_factory=list)
    right_edge: list = field(default_factory=list)
    corridor_mask: Optional[np.ndarray] = None

    def to_dict(self) -> dict:
        return {
            "status": self.status, "offset": self.offset, "confidence": round(self.confidence, 3),
            "narrowing": self.narrowing,
            "centerline": [[int(x), int(y)] for x, y in self.centerline[::4]],
        }


class PathAligner:
    def __init__(self, cfg: PathAlignmentConfig | None = None):
        self.cfg = cfg or PathAlignmentConfig()
        self._ema_offset: Optional[float] = None

    def reset(self):
        self._ema_offset = None

    def __call__(self, walkable: np.ndarray, prob: Optional[np.ndarray] = None,
                 heading_px: Optional[float] = None) -> PathAlignmentResult:
        """walkable: HxW bool mask. prob: HxW walkable probability (optional).
        heading_px: estimated heading column (defaults to image centre)."""
        c = self.cfg
        h, w = walkable.shape
        y0 = int(h * c.roi_top)
        roi = walkable[y0:].astype(np.uint8)

        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (c.morph_kernel, c.morph_kernel))
        roi = cv2.morphologyEx(roi, cv2.MORPH_OPEN, k)
        roi = cv2.morphologyEx(roi, cv2.MORPH_CLOSE, k)

        n, labels, stats, _ = cv2.connectedComponentsWithStats(roi, connectivity=8)
        if n <= 1:
            return self._lost()
        # corridor = component touching the bottom rows with the largest bottom coverage
        bottom = labels[-max(3, roi.shape[0] // 20):]
        ids, counts = np.unique(bottom[bottom > 0], return_counts=True)
        if len(ids) == 0:
            return self._lost()
        cid = int(ids[np.argmax(counts)])
        corridor = labels == cid
        if corridor.sum() < c.min_area_frac * roi.size:
            return self._lost()

        conf = float(prob[y0:][corridor].mean()) if prob is not None else 1.0

        xs_c, ys_c, le, re, widths = [], [], [], [], []
        for r in range(0, corridor.shape[0], 2):
            cols = np.flatnonzero(corridor[r])
            if cols.size == 0:
                continue
            l, rr = cols[0], cols[-1]
            le.append((l, r + y0))
            re.append((rr, r + y0))
            xs_c.append((l + rr) / 2)
            ys_c.append(r + y0)
            widths.append(rr - l)
        if len(xs_c) < 5:
            return self._lost()
        xs_c, ys_c, widths = np.array(xs_c), np.array(ys_c), np.array(widths)

        # weight near rows (bottom) more — that's where the user steps next
        wts = np.linspace(0.3, 1.0, len(xs_c))
        target = heading_px if heading_px is not None else w / 2
        raw = float(np.average(xs_c, weights=wts) - target) / w
        self._ema_offset = raw if self._ema_offset is None else (
            c.ema_alpha * raw + (1 - c.ema_alpha) * self._ema_offset)
        off = self._ema_offset

        q = max(1, len(widths) // 4)
        narrowing = bool(np.median(widths[:q]) < c.narrowing_ratio * np.median(widths[-q:]))

        if conf < c.min_confidence:
            status = "UNCERTAIN"
        elif abs(off) <= c.center_tol:
            status = "CENTERED"
        elif off < 0:
            status = "MOVE_LEFT"
        else:
            status = "MOVE_RIGHT"

        full = np.zeros_like(walkable, dtype=bool)
        full[y0:] = corridor
        return PathAlignmentResult(status, round(off, 4), conf, narrowing,
                                   list(zip(xs_c.tolist(), ys_c.tolist())), le, re, full)

    def _lost(self) -> PathAlignmentResult:
        self._ema_offset = None
        return PathAlignmentResult("LOST", None, 0.0)
