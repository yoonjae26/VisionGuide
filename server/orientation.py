"""Make phone frames upright using the gravity vector before inference.

iPhone Safari delivers frames in the UI orientation; with portrait lock on and the phone held
sideways the image arrives rotated by 90° (gravity points to the image left/right). Models are trained
on upright images, so rotating by k·90° until gravity points down (+y) is essential (owner capture
2026-11-23: corridor CENTERED 19/69 frames → 66/69 after rotation).

Convention: np.rot90(img, k) rotates counter-clockwise. For k=1 a pixel (x, y) of a W×H image maps to
(y, W-1-x); a camera-frame vector (x, y, z) maps to (y, -x, z).
"""
from __future__ import annotations

from typing import Optional

import numpy as np


class OrientationTracker:
    """Chooses k with hysteresis so a phone held near 45° does not flip every frame."""

    def __init__(self, enter: float = 0.8):
        self.k = 0
        self.enter = enter

    def update(self, grav: Optional[np.ndarray]) -> int:
        if grav is None:
            return self.k
        gx, gy = float(grav[0]), float(grav[1])
        n = max(1e-6, (gx * gx + gy * gy) ** 0.5)
        gx, gy = gx / n, gy / n          # direction of "down" in the image plane
        # dominant axis of "down"; switch only when clearly dominant (|c| >= enter ≈ 37° from axis)
        cand, comp = max(((0, gy), (1, -gx), (2, -gy), (3, gx)), key=lambda kv: kv[1])
        if cand != self.k and comp < self.enter:
            return self.k                # ambiguous (near 45°) → keep previous
        self.k = cand
        return self.k


def rot_vec(v: np.ndarray, k: int) -> np.ndarray:
    x, y, z = (float(a) for a in v)
    for _ in range(k % 4):
        x, y = y, -x
    return np.array([x, y, z], np.float32)


def rot_K(K: np.ndarray, w: int, h: int, k: int) -> np.ndarray:
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    for _ in range(k % 4):
        fx, fy, cx, cy = fy, fx, cy, w - 1 - cx
        w, h = h, w
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float32)


def unrot_point(x: float, y: float, w: int, h: int, k: int) -> tuple[float, float]:
    """Point in the rotated image (size of the rotated frame) → original frame of size w×h."""
    # forward k=1 on original (W=w, H=h): (x, y) -> (y, w-1-x); inverse: (x', y') -> (w-1-y', x')
    sizes = []
    W, H = w, h
    for _ in range(k % 4):
        sizes.append((W, H))
        W, H = H, W
    for W, H in reversed(sizes):
        x, y = W - 1 - y, x
    return x, y


def unrot_bbox_norm(b, k: int):
    """Normalized [x1, y1, x2, y2] in the rotated frame → original frame."""
    pts = [_unrot_norm(x, y, k) for x, y in ((b[0], b[1]), (b[2], b[3]), (b[0], b[3]), (b[2], b[1]))]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return [round(min(xs), 4), round(min(ys), 4), round(max(xs), 4), round(max(ys), 4)]


def _unrot_norm(x: float, y: float, k: int) -> tuple[float, float]:
    for _ in range(k % 4):
        x, y = 1 - y, x
    return x, y
