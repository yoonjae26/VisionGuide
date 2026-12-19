"""Temporal stability (spec §4.1 'EMA + tracking', §10.3 debouncing).

- N-of-M confirmation before an event becomes active.
- N-of-M absence before an event is declared gone.
- Announce once on activation; re-announce only after a cooldown.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass


@dataclass
class DebounceConfig:
    window: int = 5          # M
    on_count: int = 3        # N frames present to activate
    off_count: int = 4       # N frames absent to deactivate
    cooldown_ms: int = 6000  # min gap before repeating the same announcement


class EventDebouncer:
    def __init__(self, cfg: DebounceConfig | None = None, per_key: dict[str, DebounceConfig] | None = None):
        self.cfg = cfg or DebounceConfig()
        self.per_key = per_key or {}
        self.hist: dict[str, deque] = defaultdict(lambda: deque(maxlen=self._cfg_for("").window))
        self.active: dict[str, bool] = defaultdict(bool)
        self.last_announced: dict[str, int] = {}

    def _cfg_for(self, key: str) -> DebounceConfig:
        return self.per_key.get(key.split(":")[0], self.cfg)

    def update(self, key: str, present: bool, t_ms: int) -> tuple[bool, bool, bool]:
        """Returns (active, just_activated, just_deactivated)."""
        c = self._cfg_for(key)
        h = self.hist[key]
        if h.maxlen != c.window:
            h = self.hist[key] = deque(h, maxlen=c.window)
        h.append(present)
        was = self.active[key]
        if not was and sum(h) >= c.on_count:
            self.active[key] = True
        elif was and (len(h) - sum(h)) >= c.off_count:
            self.active[key] = False
        now = self.active[key]
        return now, (now and not was), (was and not now)

    def should_announce(self, key: str, t_ms: int, just_activated: bool) -> bool:
        c = self._cfg_for(key)
        last = self.last_announced.get(key)
        if just_activated or last is None or t_ms - last >= c.cooldown_ms:
            self.last_announced[key] = t_ms
            return True
        return False

    def forget(self, key: str):
        self.last_announced.pop(key, None)


class EMA:
    def __init__(self, alpha: float = 0.4):
        self.alpha, self.v = alpha, None

    def __call__(self, x):
        if x is None:
            self.v = None
            return None
        self.v = x if self.v is None else self.alpha * x + (1 - self.alpha) * self.v
        return self.v


class MajorityVote:
    """Sliding majority over discrete labels with a minimum agreement ratio."""

    def __init__(self, window: int = 7, min_ratio: float = 0.6, unknown: str = "UNKNOWN"):
        self.buf: deque = deque(maxlen=window)
        self.min_ratio, self.unknown = min_ratio, unknown

    def __call__(self, label: str) -> str:
        self.buf.append(label)
        vals, cnt = {}, 0
        for v in self.buf:
            vals[v] = vals.get(v, 0) + 1
        best = max(vals, key=vals.get)
        cnt = vals[best]
        return best if cnt / len(self.buf) >= self.min_ratio else self.unknown

    def reset(self):
        self.buf.clear()
