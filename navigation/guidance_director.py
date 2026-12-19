"""Navigator-style speech policy (sits between the SafetyEngine and TTS).

The SafetyEngine decides *what is true* (debounced events). This module decides *what to say and
when*, like a human sighted guide who talks only when the user has to act:

* silence is the default — no running commentary; continuous state (distance to the obstacle
  ahead, walking or not) goes to the phone as a per-frame `cue` for haptics instead of speech;
* the user's motion (ARKit pose) gates speech: while standing still nothing is repeated and no
  path corrections are given; "stop" is said only when walking towards something close
  (distance < max(1 m, speed × 1.5 s));
* everything straight ahead is ONE hazard regardless of the detector's class label, warned once,
  escalated to "stop" when it becomes close, re-warned only after walking ≥0.6 m closer;
* path coaching as a state machine with hold times; PATH_LOST once per episode and phrased as
  caution, "path found again" only if the user heard "lost";
* stairs coaching in phases: ahead → at the first step → on the stairs (periodic) → end;
* a global gap that also waits for the previous sentence to finish; stairs/stop are never delayed;
* verbosity: minimal (default) / normal / detailed;
* DEPTH_UNAVAILABLE is a status, never spoken.

It never invents information: distances / stair direction come only from the SafetyEngine events.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from language.event_schema import URGENCY_RANK, Event, EventType, Urgency


@dataclass
class DirectorConfig:
    # minimal = only what the user must act on (default for real use)
    # normal  = + occasional "keep going straight" reassurance and side obstacles
    # detailed = + more frequent reassurance (demo / training)
    verbosity: str = "minimal"
    min_gap_ms: int = 4000            # between non-critical utterances
    after_speech_ms: int = 1200       # silence after the previous sentence has finished
    chars_per_s: float = 7.0          # Korean TTS airtime estimate (rate 0.52)
    straight_hold_ms: int = 1000      # state must persist this long before it is spoken
    drift_hold_ms: int = 1200
    lost_hold_ms: int = 3000
    drift_repeat_ms: int = 5000       # repeat "a little left/right" while still drifting AND walking
    lost_repeat_ms: int = 30000
    hazard_hold_ms: int = 300         # obstacle ahead must persist this long
    hazard_clear_ms: int = 2500       # ...and be gone this long before it counts as a new obstacle
    hazard_rewarn_m: float = 0.6      # re-warn only after walking this much closer
    hazard_rewarn_min_ms: int = 2500
    stop_min_m: float = 1.0           # "stop" when closer than max(stop_min_m, speed * stop_ttc_s)
    stop_ttc_s: float = 1.5
    stationary_info_m: float = 1.5    # standing still: mention an obstacle only if it is this close
    side_clear_ms: int = 4000
    side_minimal_m: float = 0.8       # minimal verbosity: side obstacles only when this close
    stairs_continue_ms: int = 6000    # "keep climbing / descending" while on stairs
    stairs_lost_ms: int = 2500        # stairs gone this long → leave the stairs phase

    @property
    def reassure_ms(self) -> Optional[int]:
        return {"minimal": None, "normal": 20000, "detailed": 10000}.get(self.verbosity)


PATH_TYPES = {EventType.PATH_CENTERED: "STRAIGHT", EventType.MOVE_LEFT: "LEFT",
              EventType.MOVE_RIGHT: "RIGHT", EventType.PATH_LOST: "LOST"}
STAIR_TYPES = {EventType.STAIRS_UP, EventType.STAIRS_DOWN, EventType.STAIRS_UNKNOWN,
               EventType.STAIRS_START_NEAR}
OBSTACLE_TYPES = {EventType.OBSTACLE_AHEAD, EventType.OBSTACLE_LEFT, EventType.OBSTACLE_RIGHT}
NEVER_SPOKEN = {EventType.DEPTH_UNAVAILABLE, EventType.PATH_NARROWING}
SHORT = {"short": True}


def _metric(e: Event) -> Optional[float]:
    return e.distance_m if (e.distance_m is not None and e.distance_is_metric) else None


class GuidanceDirector:
    def __init__(self, cfg: DirectorConfig | None = None):
        self.cfg = cfg or DirectorConfig()
        self.reset()

    def reset(self):
        self.last_speech_ms = -10**12
        self.speech_end_ms = -10**12
        self.motion: Optional[dict] = None
        self.cue: dict = {}
        # path coaching
        self.path_spoken: Optional[str] = None      # last state that was announced
        self.path_cand: Optional[str] = None
        self.path_cand_since = 0
        self.path_last_said = -10**12
        self.was_drifting = False
        self.lost_announced = False
        # stairs coaching
        self.stair_phase: Optional[str] = None      # AHEAD / NEAR / ON
        self.stair_dir: Optional[str] = None        # UP / DOWN / None
        self.stair_last_seen = -10**12
        self.stair_last_said = -10**12
        # obstacle straight ahead = ONE hazard, whatever the detector calls it (bed/desk/person flicker)
        self.hz_first: Optional[int] = None
        self.hz_last_seen = -10**12
        self.hz_said_at: Optional[int] = None
        self.hz_said_d: Optional[float] = None
        self.hz_said_crit = False
        self.side_last_seen: dict = {}
        self.side_said: set = set()
        self.crit_last_said: dict = {}

    # ------------------------------------------------------------------ helpers
    @property
    def moving(self) -> bool:
        """Unknown motion (no ARKit pose) → assume walking, i.e. the conservative choice."""
        return True if self.motion is None else bool(self.motion.get("moving"))

    def _say(self, ev: Event, t: int) -> Event:
        self.last_speech_ms = t
        self.speech_end_ms = t + 2000   # refined by note_spoken() once the text is known
        return ev

    def note_spoken(self, t: int, text: str):
        self.speech_end_ms = t + int(1000 * len(text.replace(" ", "")) / self.cfg.chars_per_s)

    def _gap_ok(self, t: int) -> bool:
        return (t - self.last_speech_ms >= self.cfg.min_gap_ms
                and t - self.speech_end_ms >= self.cfg.after_speech_ms)

    @staticmethod
    def _mk(et: EventType, t: int, urg=Urgency.LOW, src=None, **kw) -> Event:
        kw.setdefault("extra", dict(SHORT))
        return Event(et, 1.0, src or ["guidance_director"], urg, timestamp_ms=t, **kw)

    # ------------------------------------------------------------------ main
    def step(self, active: list[Event], t: int, motion: Optional[dict] = None) -> Optional[Event]:
        self.motion = motion
        by = {}
        for e in active:
            if e.event_type not in by or URGENCY_RANK[e.urgency] > URGENCY_RANK[by[e.event_type].urgency]:
                by[e.event_type] = e
        self._update_cue(by)

        # 1) stairs phase machine (highest value) -------------------------------------
        stair_ev = self._stairs(by, t)
        if stair_ev is not None:   # stair messages are rate-limited inside _stairs → never dropped
            return self._say(stair_ev, t)

        # 2) the obstacle straight ahead ---------------------------------------------
        hz = self._hazard(active, t)
        if hz is not None:
            return self._say(hz, t)

        # 3) other critical events (camera blocked, ...) once per type every 10 s -------
        for e in sorted(active, key=lambda e: -URGENCY_RANK[e.urgency]):
            if (e.event_type in STAIR_TYPES or e.event_type in NEVER_SPOKEN
                    or e.event_type in OBSTACLE_TYPES or e.event_type in PATH_TYPES):
                continue
            if e.urgency == Urgency.CRITICAL or e.requires_stop:
                if t - self.crit_last_said.get(e.event_type, -10**12) >= 10000:
                    self.crit_last_said[e.event_type] = t
                    return self._say(e, t)

        # 4) obstacles at the side --------------------------------------------------------
        side = self._side(active, t)
        if side is not None:
            return self._say(side, t)

        # 5) path coaching (suppressed while a stair phase is active) -------------------
        if self.stair_phase is None and self._gap_ok(t):
            ev = self._path(by, t)   # commits its state only when it is actually spoken
            if ev is not None:
                return self._say(ev, t)
        return None

    # ------------------------------------------------------------------ non-verbal cue
    def _update_cue(self, by: dict):
        """Per-frame state for the phone's haptic "parking sensor" (no speech needed)."""
        a = by.get(EventType.OBSTACLE_AHEAD)
        self.cue = {"hazard": a is not None,
                    "hazard_m": _metric(a) if a else None,
                    "moving": self.motion.get("moving") if self.motion else None,
                    "speed_mps": self.motion.get("speed_mps") if self.motion else None,
                    "path": self.path_cand,
                    "stairs": self.stair_phase}

    # ------------------------------------------------------------------ hazard ahead
    def _hazard(self, active: list[Event], t: int) -> Optional[Event]:
        c = self.cfg
        ahead = [e for e in active if e.event_type == EventType.OBSTACLE_AHEAD]
        if not ahead:
            if self.hz_first is not None and t - self.hz_last_seen > c.hazard_clear_ms:
                self.hz_first, self.hz_said_at, self.hz_said_d, self.hz_said_crit = None, None, None, False
            return None
        e = min(ahead, key=lambda e: (_metric(e) if _metric(e) is not None else 99.0,
                                      -URGENCY_RANK[e.urgency]))
        d = _metric(e)
        self.hz_last_seen = t
        if self.hz_first is None:
            self.hz_first = t
        if t - self.hz_first < c.hazard_hold_ms:
            return None

        speed = (self.motion or {}).get("speed_mps") or 0.0
        stop_d = max(c.stop_min_m, speed * c.stop_ttc_s)
        if d is not None:
            crit = self.moving and d <= stop_d
        else:   # no metric distance (Safari demo): trust the safety engine's urgency
            crit = self.moving and (e.urgency == Urgency.CRITICAL or e.requires_stop)

        if self.hz_said_at is None:
            should = self.moving or (d is not None and d <= c.stationary_info_m)
        elif not self.moving:
            should = False                                        # standing still: never repeat
        elif crit and not self.hz_said_crit:
            should = t - self.hz_said_at >= 1500                  # escalate "obstacle ahead" → "stop"
        else:
            should = (d is not None and self.hz_said_d is not None
                      and self.hz_said_d - d >= c.hazard_rewarn_m
                      and t - self.hz_said_at >= c.hazard_rewarn_min_ms)
        if not should or not (crit or self._gap_ok(t)):
            return None
        self.hz_said_at, self.hz_said_d, self.hz_said_crit = t, d, crit
        return self._mk(EventType.OBSTACLE_AHEAD, t, Urgency.CRITICAL if crit else Urgency.HIGH,
                        e.source_modules, requires_stop=crit, direction="AHEAD", distance_m=e.distance_m,
                        distance_is_metric=e.distance_is_metric, object_class=e.object_class)

    # ------------------------------------------------------------------ obstacles at the side
    def _side(self, active: list[Event], t: int) -> Optional[Event]:
        c = self.cfg
        for k in list(self.side_last_seen):
            if t - self.side_last_seen[k] > c.side_clear_ms:
                self.side_last_seen.pop(k)
                self.side_said.discard(k)
        pending = None
        for e in active:
            if e.event_type not in (EventType.OBSTACLE_LEFT, EventType.OBSTACLE_RIGHT):
                continue
            k = e.event_type
            self.side_last_seen[k] = t
            if k in self.side_said or not self.moving:
                continue
            d = _metric(e)
            if c.verbosity == "minimal" and (d is None or d > c.side_minimal_m):
                continue
            if pending is None or (d if d is not None else 99.0) < (_metric(pending) or 99.0):
                pending = e
        if pending is None or not self._gap_ok(t):
            return None
        self.side_said.add(pending.event_type)
        return self._mk(pending.event_type, t, Urgency.MEDIUM, pending.source_modules,
                        direction=pending.direction, distance_m=pending.distance_m,
                        distance_is_metric=pending.distance_is_metric, object_class=pending.object_class)

    # ------------------------------------------------------------------ path
    def _path(self, by: dict, t: int) -> Optional[Event]:
        c = self.cfg
        state = None
        for et in (EventType.PATH_LOST, EventType.MOVE_LEFT, EventType.MOVE_RIGHT, EventType.PATH_CENTERED):
            if et in by:
                state = PATH_TYPES[et]
                break
        if state is None:
            return None
        if state != self.path_cand:
            self.path_cand, self.path_cand_since = state, t
        hold = {"STRAIGHT": c.straight_hold_ms, "LEFT": c.drift_hold_ms, "RIGHT": c.drift_hold_ms,
                "LOST": c.lost_hold_ms}[state]
        if t - self.path_cand_since < hold:
            return None

        prev = self.path_spoken
        first = prev is None and state == "STRAIGHT"
        if not self.moving and not first:
            return None   # standing still: corrections are pointless; state is re-evaluated later
        if state == prev:
            rep = {"STRAIGHT": c.reassure_ms, "LEFT": c.drift_repeat_ms,
                   "RIGHT": c.drift_repeat_ms, "LOST": c.lost_repeat_ms}[state]
            if rep is None or t - self.path_last_said < rep:
                return None
            et = {"STRAIGHT": EventType.KEEP_STRAIGHT, "LEFT": EventType.MOVE_LEFT,
                  "RIGHT": EventType.MOVE_RIGHT, "LOST": EventType.PATH_LOST}[state]
        elif state == "STRAIGHT":
            if prev == "LOST" and not self.lost_announced:
                self.path_spoken = state          # the user never heard "lost" → stay quiet
                return None
            et = (EventType.PATH_RECOVERED if prev == "LOST" else
                  EventType.BACK_ON_TRACK if self.was_drifting else EventType.GO_STRAIGHT)
        else:
            et = {"LEFT": EventType.MOVE_LEFT, "RIGHT": EventType.MOVE_RIGHT,
                  "LOST": EventType.PATH_LOST}[state]
        self.was_drifting = state in ("LEFT", "RIGHT")
        self.lost_announced = state == "LOST"
        self.path_spoken, self.path_last_said = state, t
        src = by.get({"STRAIGHT": EventType.PATH_CENTERED, "LEFT": EventType.MOVE_LEFT,
                      "RIGHT": EventType.MOVE_RIGHT, "LOST": EventType.PATH_LOST}[state])
        urg = Urgency.HIGH if state == "LOST" else Urgency.MEDIUM if state in ("LEFT", "RIGHT") else Urgency.LOW
        return self._mk(et, t, urg, src.source_modules if src else None)

    # ------------------------------------------------------------------ stairs
    def _stairs(self, by: dict, t: int) -> Optional[Event]:
        c = self.cfg
        seen = [e for et, e in by.items() if et in STAIR_TYPES]
        end = by.get(EventType.STAIRS_END)
        if seen:
            self.stair_last_seen = t
            d = next((e.direction for e in seen if e.event_type in (EventType.STAIRS_UP, EventType.STAIRS_DOWN)), None)
            near = by.get(EventType.STAIRS_START_NEAR)
            if near is not None and near.direction in ("UP", "DOWN"):
                d = near.direction

            if self.stair_phase is None:
                self.stair_phase, self.stair_dir, self.stair_last_said = "AHEAD", d, t
                self.path_spoken = None  # re-announce the path after the stairs
                if near is not None:
                    return self._near(d, t, near)
                e = (by.get(EventType.STAIRS_DOWN) or by.get(EventType.STAIRS_UP)
                     or by.get(EventType.STAIRS_UNKNOWN))
                return self._mk(e.event_type, t, e.urgency, e.source_modules,
                                requires_stop=e.requires_stop, direction=e.direction,
                                distance_m=e.distance_m, distance_is_metric=e.distance_is_metric)
            if d and d != self.stair_dir:          # direction resolved later → say it once
                self.stair_dir, self.stair_last_said = d, t
                e = by.get(EventType.STAIRS_UP if d == "UP" else EventType.STAIRS_DOWN)
                if e is not None:
                    return self._mk(e.event_type, t, e.urgency, e.source_modules, requires_stop=e.requires_stop,
                                    direction=d, distance_m=e.distance_m, distance_is_metric=e.distance_is_metric)
            if self.stair_phase == "AHEAD" and near is not None:
                self.stair_phase, self.stair_last_said = "NEAR", t
                return self._near(self.stair_dir, t, near)
            if t - self.stair_last_said >= c.stairs_continue_ms:
                self.stair_last_said = t
                if self.stair_phase == "AHEAD":
                    # no metric depth → we cannot tell when the first step is reached; coach caution
                    et = {"UP": EventType.STAIRS_APPROACH_UP, "DOWN": EventType.STAIRS_APPROACH_DOWN}.get(
                        self.stair_dir, EventType.STAIRS_UNKNOWN)
                    return self._mk(et, t, Urgency.HIGH, ["guidance_director", "stair_detector"],
                                    requires_stop=et == EventType.STAIRS_UNKNOWN, direction=self.stair_dir)
                self.stair_phase = "ON"
                et = {"UP": EventType.STAIRS_CONTINUE_UP, "DOWN": EventType.STAIRS_CONTINUE_DOWN}.get(
                    self.stair_dir, EventType.STOP_AND_CHECK)
                return self._mk(et, t, Urgency.MEDIUM, ["guidance_director", "stair_detector"],
                                direction=self.stair_dir)
            return None

        if self.stair_phase is not None:
            if end is not None or t - self.stair_last_seen > c.stairs_lost_ms:
                self.stair_phase, self.stair_dir = None, None
                self.path_spoken, self.path_cand = None, None
                if end is not None:
                    return self._mk(EventType.STAIRS_END, t, Urgency.MEDIUM, end.source_modules)
        elif end is not None and t - self.stair_last_said > 3000:
            self.stair_last_said = t
            return self._mk(EventType.STAIRS_END, t, Urgency.MEDIUM, end.source_modules)
        return None

    def _near(self, d: Optional[str], t: int, near: Event) -> Event:
        self.stair_phase = "NEAR"
        et = {"UP": EventType.STAIRS_CLIMB_GUIDE, "DOWN": EventType.STAIRS_DESCEND_GUIDE}.get(
            d, EventType.STAIRS_START_NEAR)
        return self._mk(et, t, Urgency.CRITICAL, near.source_modules, requires_stop=True, direction=d,
                        distance_m=near.distance_m, distance_is_metric=near.distance_is_metric)
