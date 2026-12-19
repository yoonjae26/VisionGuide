"""Tests for the deterministic decision rules (spec §11.2) and language grounding (§7.3)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from language.event_schema import Event, EventType, Urgency  # noqa: E402
from language.guidance import GuidanceGenerator  # noqa: E402
from language.korean_templates import render  # noqa: E402
from language.llm_adapter import validate  # noqa: E402
from navigation.path_alignment import PathAligner  # noqa: E402
from navigation.route_graph import RouteGraph, RouteTracker  # noqa: E402
from navigation.safety_engine import Obstacle, PerceptionFrame, SafetyEngine, StairState  # noqa: E402

T0 = 1_000_000


def run(engine, frames):
    outs = []
    for i, f in enumerate(frames):
        f.timestamp_ms = T0 + i * 100
        outs.append(engine.step(f, t_now_ms=f.timestamp_ms))
    return outs


def frame(**kw):
    return PerceptionFrame(frame_id=0, timestamp_ms=T0, **kw)


def announced(outs):
    return [o["announce"].event_type for o in outs if o["announce"]]


# ---------------------------------------------------------------- distance rules
def test_non_metric_distance_is_dropped():
    e = Event(EventType.OBSTACLE_AHEAD, 0.9, ["x"], distance_m=1.3, distance_is_metric=False)
    assert e.distance_m is None
    assert not any(c.isdigit() for c in render(e))


def test_metric_distance_is_spoken():
    e = Event(EventType.OBSTACLE_LEFT, 0.9, ["x"], distance_m=2.2, distance_is_metric=True, object_class="chair")
    assert render(e) == "왼쪽 앞 약 2미터에 의자가 있습니다."


def test_depth_invalid_means_no_distance_in_events():
    eng = SafetyEngine()
    st = StairState(present_prob=0.9, detected=True, direction="UP", direction_conf=0.9,
                    distance_m=1.0, distance_is_metric=True)
    outs = run(eng, [frame(stairs=st, depth_valid=False, path_status="CENTERED", path_confidence=0.9)
                     for _ in range(6)])
    for o in outs:
        for e in o["active"]:
            assert e.distance_m is None
            assert e.event_type != EventType.STAIRS_START_NEAR  # needs metric distance


# ---------------------------------------------------------------- stair direction
def test_unknown_direction_never_says_up_or_down():
    eng = SafetyEngine()
    st = StairState(present_prob=0.9, detected=True, direction="UNKNOWN")
    outs = run(eng, [frame(stairs=st) for _ in range(6)])
    types = announced(outs)
    assert types and types[0] == EventType.STAIRS_UNKNOWN
    txt = render(outs[[i for i, o in enumerate(outs) if o["announce"]][0]]["announce"])
    assert "올라" not in txt and "내려" not in txt


def test_low_direction_confidence_falls_back_to_unknown():
    eng = SafetyEngine()
    st = StairState(present_prob=0.9, detected=True, direction="DOWN", direction_conf=0.4)
    outs = run(eng, [frame(stairs=st) for _ in range(6)])
    assert EventType.STAIRS_DOWN not in announced(outs)
    assert EventType.STAIRS_UNKNOWN in announced(outs)


def test_stairs_suppress_flat_path_guidance():
    eng = SafetyEngine()
    st = StairState(present_prob=0.9, detected=True, direction="UP", direction_conf=0.9)
    outs = run(eng, [frame(stairs=st, path_status="MOVE_LEFT", path_confidence=0.9) for _ in range(8)])
    assert all(e.event_type not in (EventType.MOVE_LEFT, EventType.PATH_CENTERED)
               for o in outs for e in o["active"])


def test_stairs_end_needs_several_flat_frames():
    eng = SafetyEngine()
    st_on = StairState(present_prob=0.9, detected=True, direction="UP", direction_conf=0.9)
    flat = [frame(path_status="CENTERED", path_confidence=0.9) for _ in range(12)]
    outs = run(eng, [frame(stairs=st_on) for _ in range(12)] + flat)
    flat_outs = outs[12:]
    first = next(i for i, o in enumerate(flat_outs) if any(e.event_type == EventType.STAIRS_END for e in o["active"]))
    assert first >= 2  # not declared on the first flat frame


# ---------------------------------------------------------------- path / camera / stale
def test_low_path_confidence_requests_stop():
    eng = SafetyEngine()
    outs = run(eng, [frame(path_status="MOVE_LEFT", path_confidence=0.3) for _ in range(6)])
    assert EventType.PATH_LOST in announced(outs)
    assert EventType.MOVE_LEFT not in announced(outs)


def test_camera_blocked_overrides_everything():
    eng = SafetyEngine()
    outs = run(eng, [frame(camera_blocked=True, path_status="CENTERED", path_confidence=0.9) for _ in range(4)])
    assert announced(outs) == [EventType.CAMERA_BLOCKED]


def test_stale_frame_produces_nothing():
    eng = SafetyEngine()
    f = frame(path_status="MOVE_LEFT", path_confidence=0.9)
    out = eng.step(f, t_now_ms=T0 + 5000)
    assert out["stale"] and out["announce"] is None


def test_no_repeat_every_frame():
    eng = SafetyEngine()
    o = Obstacle("chair", (0.4, 0.5, 0.6, 0.95), 0.9, "AHEAD")
    outs = run(eng, [frame(obstacles=[o], path_status="CENTERED", path_confidence=0.9) for _ in range(20)])
    assert announced(outs).count(EventType.OBSTACLE_AHEAD) == 1


def test_single_frame_detection_not_announced():
    eng = SafetyEngine()
    o = Obstacle("chair", (0.4, 0.5, 0.6, 0.95), 0.9, "AHEAD")
    outs = run(eng, [frame(obstacles=[o])] + [frame() for _ in range(5)])
    assert EventType.OBSTACLE_AHEAD not in announced(outs)


def test_localization_lost_never_claims_on_route():
    eng = SafetyEngine()
    outs = run(eng, [frame(localization_ok=False, route_status="ON_ROUTE", path_status="CENTERED",
                           path_confidence=0.9) for _ in range(10)])
    assert all(e.event_type != EventType.ON_ROUTE for o in outs for e in o["active"])


def test_critical_events_bypass_llm():
    class FakeLLM:
        def generate(self, ev):
            raise AssertionError("LLM must not be called for critical events")
    g = GuidanceGenerator()
    g.llm = FakeLLM()
    text, src = g(Event(EventType.STAIRS_DOWN, 0.9, ["x"], Urgency.CRITICAL, direction="DOWN"))
    assert src == "template" and "내려가는" in text


# ---------------------------------------------------------------- validator
def test_validator_rejects_invented_facts():
    ev = Event(EventType.OBSTACLE_AHEAD, 0.9, ["x"], object_class="chair")
    assert validate("앞에 의자가 있습니다.", ev)
    assert not validate("앞 2미터에 의자가 있습니다.", ev)            # invented distance
    assert not validate("앞에 의자가 있습니다. 왼쪽으로 피하세요.", ev)  # invented side
    assert not validate("앞에 의자가 있지만 안전합니다.", ev)           # reassurance
    st = Event(EventType.STAIRS_UNKNOWN, 0.9, ["x"])
    assert not validate("앞에 올라가는 계단이 있습니다.", st)


# ---------------------------------------------------------------- path alignment
def test_path_alignment_left_right_centered():
    al = PathAligner()
    m = np.zeros((240, 320), bool)
    m[120:, 40:140] = True  # walkable area on the left
    assert al(m).status == "MOVE_LEFT"
    al.reset()
    m = np.zeros((240, 320), bool)
    m[120:, 110:210] = True
    assert al(m).status == "CENTERED"
    al.reset()
    assert al(np.zeros((240, 320), bool)).status == "LOST"


# ---------------------------------------------------------------- route graph
def test_route_tracker(tmp_path):
    p = tmp_path / "g.json"
    p.write_text('{"nodes":[{"id":"A","x":0,"y":0},{"id":"B","x":10,"y":0},{"id":"C","x":10,"y":10,'
                 '"kind":"stairs"}],"edges":[{"from":"A","to":"B"},{"from":"B","to":"C"}]}')
    g = RouteGraph.load(str(p))
    assert g.shortest_path("A", "C") == ["A", "B", "C"]
    tr = RouteTracker(g, ["A", "B", "C"])
    assert tr.update(2, 0, 0.0, True)["status"] == "ON_ROUTE"
    assert tr.update(2, 0, np.pi / 2, True)["status"] == "OFF_RIGHT"  # facing +y, target at +x → turn right
    assert tr.update(2, 0, 0.0, False)["localization_ok"] is False
    assert tr.update(9.5, 0, 0.0, True)["status"] == "WAYPOINT"
