"""Deterministic Navigation & Safety Engine (spec §11).

Consumes per-frame perception (already produced by vision models) and emits
prioritised, debounced events. No LLM involvement. Decision rules (§11.2):

- depth unavailable            → never attach a distance
- stairs direction unknown     → never say up/down
- path confidence low          → stop direction guidance, ask to check surroundings
- localization lost            → never claim on-route
- camera blocked               → ask to clear camera view
- stale / disconnected         → no old guidance
- high-risk events             → fixed template (enforced in language layer)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from inference.temporal_fusion import DebounceConfig, EventDebouncer
from language.event_schema import URGENCY_RANK, Event, EventType, Urgency, now_ms


@dataclass
class Obstacle:
    cls: str
    bbox: tuple[float, float, float, float]  # x1,y1,x2,y2 normalised [0,1]
    confidence: float
    position: str = "AHEAD"                  # LEFT / AHEAD / RIGHT
    distance_m: Optional[float] = None
    distance_is_metric: bool = False
    in_path: bool = False                    # overlaps walkable corridor ahead
    track_id: Optional[int] = None

    def to_dict(self):
        return {"class": self.cls, "bbox": [round(v, 4) for v in self.bbox],
                "confidence": round(self.confidence, 3), "position": self.position,
                "distance_m": None if self.distance_m is None else round(self.distance_m, 2),
                "distance_is_metric": self.distance_is_metric, "in_path": self.in_path}


@dataclass
class StairState:
    present_prob: float = 0.0                # stair classifier P(stairs)
    detected: bool = False                   # after temporal confirmation
    direction: str = "UNKNOWN"               # UP / DOWN / UNKNOWN
    direction_conf: float = 0.0
    distance_m: Optional[float] = None       # to first stair edge, metric only
    distance_is_metric: bool = False
    num_edges: int = 0
    on_stairs: bool = False                  # user is currently on a staircase

    def to_dict(self):
        return {"detected": self.detected, "present_prob": round(self.present_prob, 3),
                "direction": self.direction if self.detected else None,
                "direction_confidence": round(self.direction_conf, 3),
                "distance_m": None if self.distance_m is None else round(self.distance_m, 2),
                "distance_is_metric": self.distance_is_metric, "num_edges": self.num_edges}


@dataclass
class PerceptionFrame:
    frame_id: int
    timestamp_ms: int
    path_status: str = "UNCERTAIN"           # CENTERED / MOVE_LEFT / MOVE_RIGHT / LOST / UNCERTAIN
    path_confidence: float = 0.0
    path_narrowing: bool = False
    obstacles: list[Obstacle] = field(default_factory=list)
    stairs: StairState = field(default_factory=StairState)
    depth_valid: bool = False
    depth_is_metric: bool = False
    camera_blocked: bool = False
    localization_ok: Optional[bool] = None   # None = route navigation not active
    route_status: Optional[str] = None       # ON_ROUTE / OFF_LEFT / OFF_RIGHT / WAYPOINT / None
    doors: list[Obstacle] = field(default_factory=list)


@dataclass
class SafetyConfig:
    obstacle_min_conf: float = 0.40
    obstacle_stop_dist_m: float = 1.2        # metric only
    obstacle_warn_dist_m: float = 3.0
    obstacle_area_warn: float = 0.06         # bbox area fraction, used when no metric depth
    stair_near_dist_m: float = 1.5
    stair_dir_min_conf: float = 0.7
    path_min_conf: float = 0.55
    max_frame_age_ms: int = 1200


PRIORITY = [  # lower index = more important when urgency ties
    EventType.SERVER_DISCONNECTED, EventType.CAMERA_BLOCKED, EventType.STAIRS_START_NEAR,
    EventType.STAIRS_DOWN, EventType.STAIRS_UNKNOWN, EventType.STAIRS_UP, EventType.OBSTACLE_AHEAD,
    EventType.STAIRS_END, EventType.PATH_LOST, EventType.STOP_AND_CHECK, EventType.OBSTACLE_LEFT,
    EventType.OBSTACLE_RIGHT, EventType.LOCALIZATION_LOST, EventType.OFF_ROUTE_LEFT,
    EventType.OFF_ROUTE_RIGHT, EventType.MOVE_LEFT, EventType.MOVE_RIGHT, EventType.PATH_NARROWING,
    EventType.DOOR_AHEAD, EventType.ELEVATOR_AHEAD, EventType.WAYPOINT_REACHED,
    EventType.DEPTH_UNAVAILABLE, EventType.ON_ROUTE, EventType.PATH_CENTERED,
]
_PRI = {e: i for i, e in enumerate(PRIORITY)}


class SafetyEngine:
    def __init__(self, cfg: SafetyConfig | None = None):
        self.cfg = cfg or SafetyConfig()
        fast = DebounceConfig(window=4, on_count=2, off_count=3, cooldown_ms=5000)
        stairs = DebounceConfig(window=6, on_count=3, off_count=5, cooldown_ms=8000)
        path = DebounceConfig(window=6, on_count=4, off_count=3, cooldown_ms=4000)
        quiet = DebounceConfig(window=8, on_count=6, off_count=3, cooldown_ms=20000)
        self.deb = EventDebouncer(DebounceConfig(), per_key={
            "OBSTACLE_AHEAD": fast, "OBSTACLE_LEFT": fast, "OBSTACLE_RIGHT": fast,
            "STAIRS_UP": stairs, "STAIRS_DOWN": stairs, "STAIRS_UNKNOWN": stairs,
            "STAIRS_START_NEAR": stairs, "STAIRS_END": stairs,
            "MOVE_LEFT": path, "MOVE_RIGHT": path, "PATH_LOST": path, "PATH_NARROWING": path,
            "PATH_CENTERED": quiet, "DEPTH_UNAVAILABLE": quiet, "ON_ROUTE": quiet,
            "CAMERA_BLOCKED": fast,
        })
        self._was_on_stairs_frames = 0
        self._flat_after_stairs = 0

    # ------------------------------------------------------------------ candidates
    def _candidates(self, f: PerceptionFrame) -> list[Event]:
        c, out = self.cfg, []
        t = f.timestamp_ms

        def ev(et, conf, src, urg=Urgency.LOW, **kw):
            out.append(Event(et, round(float(conf), 3), src, urg, timestamp_ms=t, **kw))

        if f.camera_blocked:
            ev(EventType.CAMERA_BLOCKED, 1.0, ["frame_quality"], Urgency.HIGH, requires_stop=True)
            return out  # nothing else is trustworthy

        # ---- stairs (highest-value module) -----------------------------------
        s = f.stairs
        if s.detected:
            dist = s.distance_m if (s.distance_is_metric and f.depth_valid) else None
            metric = dist is not None
            known = s.direction in ("UP", "DOWN") and s.direction_conf >= c.stair_dir_min_conf
            if metric and dist <= c.stair_near_dist_m:
                ev(EventType.STAIRS_START_NEAR, s.present_prob, ["stair_detector", "metric_depth"],
                   Urgency.CRITICAL, requires_stop=True, distance_m=dist, distance_is_metric=True,
                   direction=s.direction if known else None)
            if known:
                et = EventType.STAIRS_UP if s.direction == "UP" else EventType.STAIRS_DOWN
                urg = Urgency.CRITICAL if s.direction == "DOWN" else Urgency.HIGH
                ev(et, min(s.present_prob, s.direction_conf), ["stair_detector", "stair_geometry"],
                   urg, requires_stop=s.direction == "DOWN", direction=s.direction,
                   distance_m=dist, distance_is_metric=metric)
            else:
                ev(EventType.STAIRS_UNKNOWN, s.present_prob, ["stair_detector"], Urgency.HIGH,
                   requires_stop=True, distance_m=dist, distance_is_metric=metric)

        # stairs end: was on stairs for a while, now flat for several frames
        if s.on_stairs or s.detected:
            self._was_on_stairs_frames += 1
            self._flat_after_stairs = 0
        elif self._was_on_stairs_frames >= 10:
            self._flat_after_stairs += 1
            if f.path_status in ("CENTERED", "MOVE_LEFT", "MOVE_RIGHT") and f.path_confidence >= c.path_min_conf:
                ev(EventType.STAIRS_END, f.path_confidence, ["stair_detector", "path_segmentation"],
                   Urgency.MEDIUM)
            if self._flat_after_stairs > 30:
                self._was_on_stairs_frames = 0

        # ---- obstacles --------------------------------------------------------
        for o in f.obstacles:
            if o.confidence < c.obstacle_min_conf:
                continue
            metric = o.distance_is_metric and o.distance_m is not None and f.depth_valid
            x1, y1, x2, y2 = o.bbox
            area = (x2 - x1) * (y2 - y1)
            if metric:
                if o.distance_m > c.obstacle_warn_dist_m:
                    continue
                close = o.distance_m <= c.obstacle_stop_dist_m
            else:
                if area < c.obstacle_area_warn and y2 < 0.75:
                    continue  # small and far up the image → not yet relevant
                close = area > 0.25 or y2 > 0.92
            if o.position == "AHEAD" or o.in_path:
                et, urg = EventType.OBSTACLE_AHEAD, Urgency.CRITICAL if close else Urgency.HIGH
            elif o.position == "LEFT":
                et, urg = EventType.OBSTACLE_LEFT, Urgency.HIGH if close else Urgency.MEDIUM
            else:
                et, urg = EventType.OBSTACLE_RIGHT, Urgency.HIGH if close else Urgency.MEDIUM
            ev(et, o.confidence, ["object_detector"] + (["metric_depth"] if metric else []), urg,
               requires_stop=close and et == EventType.OBSTACLE_AHEAD, object_class=o.cls,
               direction=o.position, distance_m=o.distance_m if metric else None,
               distance_is_metric=metric)

        for d in f.doors:
            if d.confidence >= 0.5:
                et = EventType.ELEVATOR_AHEAD if d.cls == "elevator" else EventType.DOOR_AHEAD
                ev(et, d.confidence, ["object_detector"], Urgency.LOW, object_class=d.cls)

        # ---- path (suppressed while stairs are active: §4.2 '계단 발견 시 전환') ----
        if not s.detected and not s.on_stairs:
            if f.path_status in ("LOST", "UNCERTAIN") or f.path_confidence < c.path_min_conf:
                ev(EventType.PATH_LOST, 1 - f.path_confidence, ["path_segmentation"], Urgency.HIGH,
                   requires_stop=True)
            else:
                m = {"CENTERED": EventType.PATH_CENTERED, "MOVE_LEFT": EventType.MOVE_LEFT,
                     "MOVE_RIGHT": EventType.MOVE_RIGHT}
                ev(m[f.path_status], f.path_confidence, ["path_segmentation"],
                   Urgency.LOW if f.path_status == "CENTERED" else Urgency.MEDIUM)
                if f.path_narrowing:
                    ev(EventType.PATH_NARROWING, f.path_confidence, ["path_segmentation"], Urgency.LOW)

        # ---- route-level (only when route navigation is active) ---------------
        if f.localization_ok is False:
            ev(EventType.LOCALIZATION_LOST, 1.0, ["localization"], Urgency.MEDIUM)
        elif f.localization_ok and f.route_status:
            m = {"ON_ROUTE": EventType.ON_ROUTE, "OFF_LEFT": EventType.OFF_ROUTE_LEFT,
                 "OFF_RIGHT": EventType.OFF_ROUTE_RIGHT, "WAYPOINT": EventType.WAYPOINT_REACHED}
            if f.route_status in m:
                ev(m[f.route_status], 0.8, ["route_graph", "localization"],
                   Urgency.MEDIUM if f.route_status.startswith("OFF") else Urgency.LOW)

        if not f.depth_valid:
            ev(EventType.DEPTH_UNAVAILABLE, 1.0, ["metric_depth"], Urgency.LOW)
        return out

    # ------------------------------------------------------------------ public
    def step(self, f: PerceptionFrame, t_now_ms: Optional[int] = None) -> dict:
        """Returns {'active': [Event], 'announce': Event|None, 'stale': bool}."""
        t_now = t_now_ms or now_ms()
        if t_now - f.timestamp_ms > self.cfg.max_frame_age_ms:
            return {"active": [], "announce": None, "stale": True}

        cands = self._candidates(f)
        by_type: dict[EventType, Event] = {}
        for e in cands:  # keep strongest per type
            if e.event_type not in by_type or URGENCY_RANK[e.urgency] > URGENCY_RANK[by_type[e.event_type].urgency]:
                by_type[e.event_type] = e

        active, fresh = [], []
        for et in EventType:
            present = et in by_type
            is_active, just_on, _ = self.deb.update(et.value, present, f.timestamp_ms)
            if is_active and present:
                e = by_type[et]
                active.append(e)
                if self.deb.should_announce(et.value, f.timestamp_ms, just_on):
                    fresh.append(e)

        # mutually exclusive path hints: drop centered when a move hint is active
        types = {e.event_type for e in active}
        if types & {EventType.MOVE_LEFT, EventType.MOVE_RIGHT, EventType.PATH_LOST}:
            fresh = [e for e in fresh if e.event_type != EventType.PATH_CENTERED]

        key = lambda e: (-URGENCY_RANK[e.urgency], _PRI.get(e.event_type, 99))
        active.sort(key=key)
        fresh.sort(key=key)
        return {"active": active, "announce": fresh[0] if fresh else None, "stale": False}

    @staticmethod
    def disconnected_event() -> Event:
        return Event(EventType.SERVER_DISCONNECTED, 1.0, ["network"], Urgency.CRITICAL,
                     requires_stop=True)
