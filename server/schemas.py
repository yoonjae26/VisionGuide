"""WebSocket message schemas (spec §13).

Client → server: one JSON text message (header) followed by one binary message (JPEG bytes),
or a single JSON with base64 'jpeg_b64'. Optional depth is float16 little-endian, row-major.
"""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class FrameHeader(BaseModel):
    type: str = "frame"
    frame_id: int
    timestamp_ms: int                      # client capture time (ms, client clock)
    width: Optional[int] = None
    height: Optional[int] = None
    intrinsics: Optional[list[float]] = None   # [fx, fy, cx, cy] at sent resolution
    camera_pose: Optional[list[float]] = None  # 16 floats, column-major (ARKit simd_float4x4)
    gravity: Optional[list[float]] = None      # camera-frame gravity unit vector (x right, y down, z fwd)
    tracking_state: Optional[str] = None       # normal / limited / notAvailable
    depth_shape: Optional[list[int]] = None    # [h, w] if a depth binary follows the jpeg
    depth_conf: bool = False                   # a uint8 confidence binary follows depth
    capabilities: dict = Field(default_factory=dict)  # e.g. {"sceneDepth": true}
    jpeg_b64: Optional[str] = None


class ControlMessage(BaseModel):
    type: str                              # "pause" | "resume" | "reset" | "describe" | "set_anchor" | "set_route" | "ping"
    payload: dict = Field(default_factory=dict)
