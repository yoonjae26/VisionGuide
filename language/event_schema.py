"""Structured safety/navigation events (spec §7.1, §11.1).

The vision + navigation engine emits these; templates or the LLM only *phrase* them.
Nothing downstream may invent a field that is absent here (e.g. distance when depth
is unavailable, direction when stairs direction is unknown).
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Optional


class EventType(str, Enum):
    PATH_CENTERED = "PATH_CENTERED"
    MOVE_LEFT = "MOVE_LEFT"
    MOVE_RIGHT = "MOVE_RIGHT"
    PATH_NARROWING = "PATH_NARROWING"
    PATH_LOST = "PATH_LOST"
    OBSTACLE_AHEAD = "OBSTACLE_AHEAD"
    OBSTACLE_LEFT = "OBSTACLE_LEFT"
    OBSTACLE_RIGHT = "OBSTACLE_RIGHT"
    STAIRS_UP = "STAIRS_UP"
    STAIRS_DOWN = "STAIRS_DOWN"
    STAIRS_UNKNOWN = "STAIRS_UNKNOWN"
    STAIRS_START_NEAR = "STAIRS_START_NEAR"
    STAIRS_END = "STAIRS_END"
    DOOR_AHEAD = "DOOR_AHEAD"
    ELEVATOR_AHEAD = "ELEVATOR_AHEAD"
    OFF_ROUTE_LEFT = "OFF_ROUTE_LEFT"
    OFF_ROUTE_RIGHT = "OFF_ROUTE_RIGHT"
    ON_ROUTE = "ON_ROUTE"
    WAYPOINT_REACHED = "WAYPOINT_REACHED"
    CAMERA_BLOCKED = "CAMERA_BLOCKED"
    DEPTH_UNAVAILABLE = "DEPTH_UNAVAILABLE"
    LOCALIZATION_LOST = "LOCALIZATION_LOST"
    SERVER_DISCONNECTED = "SERVER_DISCONNECTED"
    STOP_AND_CHECK = "STOP_AND_CHECK"
    # navigator coaching (navigation/guidance_director.py)
    GO_STRAIGHT = "GO_STRAIGHT"
    KEEP_STRAIGHT = "KEEP_STRAIGHT"
    BACK_ON_TRACK = "BACK_ON_TRACK"
    PATH_RECOVERED = "PATH_RECOVERED"
    STAIRS_APPROACH_UP = "STAIRS_APPROACH_UP"
    STAIRS_APPROACH_DOWN = "STAIRS_APPROACH_DOWN"
    STAIRS_CLIMB_GUIDE = "STAIRS_CLIMB_GUIDE"
    STAIRS_DESCEND_GUIDE = "STAIRS_DESCEND_GUIDE"
    STAIRS_CONTINUE_UP = "STAIRS_CONTINUE_UP"
    STAIRS_CONTINUE_DOWN = "STAIRS_CONTINUE_DOWN"


class Urgency(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


URGENCY_RANK = {Urgency.LOW: 0, Urgency.MEDIUM: 1, Urgency.HIGH: 2, Urgency.CRITICAL: 3}

# Events that must never go through the LLM (spec §11.2: high-risk → fixed sentence).
CRITICAL_EVENTS = {
    EventType.STAIRS_UP, EventType.STAIRS_DOWN, EventType.STAIRS_UNKNOWN,
    EventType.STAIRS_START_NEAR, EventType.OBSTACLE_AHEAD, EventType.PATH_LOST,
    EventType.CAMERA_BLOCKED, EventType.SERVER_DISCONNECTED, EventType.STOP_AND_CHECK,
    EventType.STAIRS_APPROACH_UP, EventType.STAIRS_APPROACH_DOWN, EventType.STAIRS_CLIMB_GUIDE,
    EventType.STAIRS_DESCEND_GUIDE, EventType.STAIRS_CONTINUE_UP, EventType.STAIRS_CONTINUE_DOWN,
}


def now_ms() -> int:
    return int(time.time() * 1000)


@dataclass
class Event:
    event_type: EventType
    confidence: float
    source_modules: list[str]
    urgency: Urgency = Urgency.LOW
    timestamp_ms: int = field(default_factory=now_ms)
    valid_until_ms: int = 1500  # validity window relative to timestamp
    requires_stop: bool = False
    direction: Optional[str] = None  # LEFT/RIGHT/AHEAD/UP/DOWN — only when known
    distance_m: Optional[float] = None  # only from metric depth / LiDAR, else None
    distance_is_metric: bool = False
    object_class: Optional[str] = None
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        # Enforce: a distance is only allowed if flagged as metric.
        if self.distance_m is not None and not self.distance_is_metric:
            self.distance_m = None
        if self.event_type == EventType.STAIRS_UNKNOWN:
            self.direction = None

    def is_valid(self, t_ms: Optional[int] = None) -> bool:
        return (t_ms or now_ms()) - self.timestamp_ms <= self.valid_until_ms

    @property
    def is_critical(self) -> bool:
        return self.event_type in CRITICAL_EVENTS or self.urgency == Urgency.CRITICAL

    def to_dict(self) -> dict:
        d = asdict(self)
        d["event_type"] = self.event_type.value
        d["urgency"] = self.urgency.value
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Event":
        d = dict(d)
        d["event_type"] = EventType(d["event_type"])
        d["urgency"] = Urgency(d.get("urgency", "LOW"))
        return cls(**d)
