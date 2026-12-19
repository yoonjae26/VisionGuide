"""Is the user walking? Horizontal speed from the ARKit camera pose (world frame, gravity-aligned, metres).

A human guide does not keep shouting "stop" at someone who is already standing still, so the
speech policy needs to know whether the user is moving. Without a pose (Safari demo) or while
ARKit tracking is not "normal", motion is unknown → callers fall back to conservative behaviour.
"""
from __future__ import annotations

import math
from collections import deque
from typing import Optional


class MotionTracker:
    def __init__(self, window_ms: int = 1200, min_span_ms: int = 500,
                 enter_mps: float = 0.35, exit_mps: float = 0.15):
        self.window_ms, self.min_span_ms = window_ms, min_span_ms
        self.enter, self.exit = enter_mps, exit_mps
        self.reset()

    def reset(self):
        self.samples: deque = deque()
        self.moving = False

    def update(self, pose: Optional[list], tracking: Optional[str], t_ms: int) -> Optional[dict]:
        """pose: 16 floats column-major (simd_float4x4); translation = pose[12:15]."""
        if not pose or len(pose) != 16 or (tracking and tracking != "normal"):
            self.reset()
            return None
        x, z = float(pose[12]), float(pose[14])
        self.samples.append((t_ms, x, z))
        while self.samples and t_ms - self.samples[0][0] > self.window_ms:
            self.samples.popleft()
        t0, x0, z0 = self.samples[0]
        span = t_ms - t0
        if span < self.min_span_ms:
            return {"moving": self.moving, "speed_mps": None}
        speed = math.hypot(x - x0, z - z0) / (span / 1000.0)
        if self.moving and speed < self.exit:
            self.moving = False
        elif not self.moving and speed > self.enter:
            self.moving = True
        return {"moving": self.moving, "speed_mps": round(speed, 2)}
