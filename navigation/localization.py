"""Localization state from device pose (ARKit VIO) — spec §5.2.

The phone sends camera pose (4x4 transform, ARKit world frame) and tracking state.
A start anchor (QR / manual) maps ARKit world → building map frame.
Until the iPhone app exists this is fed by recorded sessions or left inactive
(localization_ok=None → route events are not produced at all).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class Anchor:
    """ARKit world position/yaw at the moment the user stood on a known map node."""
    world_xz: tuple[float, float]
    world_yaw: float
    map_xy: tuple[float, float]
    map_yaw: float


class Localizer:
    def __init__(self, max_lost_frames: int = 5):
        self.anchor: Optional[Anchor] = None
        self.lost = 0
        self.max_lost = max_lost_frames

    def set_anchor(self, pose: np.ndarray, map_xy, map_yaw: float):
        x, z, yaw = self._xz_yaw(pose)
        self.anchor = Anchor((x, z), yaw, tuple(map_xy), map_yaw)

    @staticmethod
    def _xz_yaw(pose: np.ndarray):
        pose = np.asarray(pose, dtype=float).reshape(4, 4)
        x, z = pose[0, 3], pose[2, 3]
        fwd = -pose[:3, 2]  # ARKit camera looks along -Z
        yaw = math.atan2(-fwd[2], fwd[0])  # ground-plane heading, CCW from +x
        return x, z, yaw

    def update(self, pose: Optional[np.ndarray], tracking_state: str) -> dict:
        if self.anchor is None:
            return {"active": False, "ok": None}
        if pose is None or tracking_state != "normal":
            self.lost += 1
            # any tracking loss → do not claim we are on route (§11.2)
            return {"active": True, "ok": False, "lost_frames": self.lost}
        self.lost = 0
        x, z, yaw = self._xz_yaw(pose)
        a = self.anchor
        dx, dz = x - a.world_xz[0], -(z - a.world_xz[1])  # -z = forward in ARKit
        rot = a.map_yaw - a.world_yaw
        mx = a.map_xy[0] + dx * math.cos(rot) - dz * math.sin(rot)
        my = a.map_xy[1] + dx * math.sin(rot) + dz * math.cos(rot)
        return {"active": True, "ok": True, "x": mx, "y": my, "yaw": yaw + rot}
