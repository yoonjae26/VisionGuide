"""Navigator speech policy: frequency limits, motion gating, hazard tracking, stairs coaching."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from language.event_schema import Event, EventType as E, Urgency  # noqa: E402
from language.korean_templates import render  # noqa: E402
from navigation.guidance_director import DirectorConfig, GuidanceDirector  # noqa: E402
from navigation.motion import MotionTracker  # noqa: E402
from navigation.scene_summary import describe  # noqa: E402

DT = 100  # 10 fps
WALK = {"moving": True, "speed_mps": 0.9}
STILL = {"moving": False, "speed_mps": 0.0}


def ev(et, urg=Urgency.LOW, **kw):
    return Event(et, 0.9, ["test"], urg, **kw)


def obstacle(d, cls="dining table", et=E.OBSTACLE_AHEAD):
    crit = et == E.OBSTACLE_AHEAD and d < 1.0
    return ev(et, Urgency.CRITICAL if crit else Urgency.HIGH, requires_stop=crit, object_class=cls,
              distance_m=d, distance_is_metric=True)


def run(director, frames, t0=0, motion=None):
    """frames: list of event lists (one per 100 ms); motion: dict or per-frame list. → [(t, Event)]"""
    said = []
    for i, active in enumerate(frames):
        t = t0 + i * DT
        m = motion[i] if isinstance(motion, list) else motion
        out = director.step(active, t, m)
        if out is not None:
            director.note_spoken(t, render(out))  # every spoken event must have a phrase
            said.append((t, out))
    return said


def types(said):
    return [e.event_type for _, e in said]


# ---------------------------------------------------------------- frequency
def test_flickering_path_lost_is_not_spammed():
    d = GuidanceDirector()
    frames = [[ev(E.PATH_LOST, Urgency.HIGH, requires_stop=True), ev(E.DEPTH_UNAVAILABLE)] if i % 2 else
              [ev(E.DEPTH_UNAVAILABLE)] for i in range(100)]  # 10 s of flicker
    assert len(run(d, frames)) <= 1


def test_depth_unavailable_never_spoken():
    assert run(GuidanceDirector(), [[ev(E.DEPTH_UNAVAILABLE)]] * 200) == []


def test_minimal_straight_walk_says_it_once():
    said = run(GuidanceDirector(), [[ev(E.PATH_CENTERED)]] * 300, motion=WALK)  # 30 s
    assert types(said) == [E.GO_STRAIGHT]


def test_normal_verbosity_reassures_rarely():
    d = GuidanceDirector(DirectorConfig(verbosity="normal"))
    said = types(run(d, [[ev(E.PATH_CENTERED)]] * 300, motion=WALK))  # 30 s
    assert said[0] == E.GO_STRAIGHT and said[1:] == [E.KEEP_STRAIGHT]


def test_drift_correction_and_back_on_track():
    d = GuidanceDirector()
    frames = ([[ev(E.PATH_CENTERED)]] * 20 + [[ev(E.MOVE_RIGHT, Urgency.MEDIUM)]] * 80
              + [[ev(E.PATH_CENTERED)]] * 50)
    said = types(run(d, frames, motion=WALK))
    assert said[0] == E.GO_STRAIGHT
    assert 1 <= said.count(E.MOVE_RIGHT) <= 2       # first correction + one repeat after 5 s
    assert said[-1] == E.BACK_ON_TRACK


def test_no_path_corrections_while_standing_still():
    d = GuidanceDirector()
    frames = [[ev(E.PATH_CENTERED)]] * 20 + [[ev(E.MOVE_LEFT, Urgency.MEDIUM)]] * 100
    said = types(run(d, frames, motion=STILL))
    assert said == [E.GO_STRAIGHT]


def test_lost_then_recovered():
    d = GuidanceDirector()
    frames = [[ev(E.PATH_LOST, Urgency.HIGH, requires_stop=True)]] * 40 + [[ev(E.PATH_CENTERED)]] * 50
    said = run(d, frames, motion=WALK)
    assert types(said) == [E.PATH_LOST, E.PATH_RECOVERED]
    assert not said[0][1].requires_stop               # phrased as caution, not "stop"


def test_short_lost_episode_is_silent():
    d = GuidanceDirector()
    frames = ([[ev(E.PATH_CENTERED)]] * 20 + [[ev(E.PATH_LOST, Urgency.HIGH)]] * 20
              + [[ev(E.PATH_CENTERED)]] * 40)
    assert types(run(d, frames, motion=WALK)) == [E.GO_STRAIGHT]


def test_waits_for_previous_sentence_to_finish():
    d = GuidanceDirector()
    d.step([ev(E.PATH_CENTERED)], 0, WALK)
    out = d.step([ev(E.PATH_CENTERED)], 1000, WALK)
    assert out is not None
    d.note_spoken(1000, "아주 아주 긴 문장입니다 " * 6)   # ~9 s of speech
    said = run(d, [[ev(E.OBSTACLE_RIGHT, distance_m=0.6, distance_is_metric=True, object_class="person")]] * 60,
               t0=1100, motion=WALK)
    assert all(t >= 1000 + 9000 for t, _ in said)


# ---------------------------------------------------------------- hazard ahead (log of 2026-11-24)
def test_label_flicker_is_one_hazard_and_standing_still_never_repeats():
    d = GuidanceDirector()
    labels = ["bed", "dining table", "person", None]
    frames = [[obstacle(0.8, labels[i % 4])] for i in range(260)]   # 26 s next to furniture
    said = run(d, frames, motion=STILL)
    assert len(said) == 1
    assert not said[0][1].requires_stop                # not walking → no "stop", just information


def test_walking_towards_obstacle_warns_then_stops():
    d = GuidanceDirector()
    dist = [3.0 - 0.09 * i for i in range(30)]          # 0.9 m/s towards a desk, 3.0 m → 0.39 m
    said = run(d, [[obstacle(x)] for x in dist], motion=WALK)
    evs = [e for _, e in said]
    assert evs[0].event_type == E.OBSTACLE_AHEAD and not evs[0].requires_stop
    assert any(e.requires_stop for e in evs)            # escalated to "stop" when close
    assert len(evs) <= 3
    assert render(next(e for e in evs if e.requires_stop)).startswith("멈추세요")


def test_hazard_rearms_after_it_is_gone():
    d = GuidanceDirector()
    frames = [[obstacle(2.0)]] * 10 + [[]] * 40 + [[obstacle(2.0)]] * 10
    assert len(run(d, frames, motion=WALK)) == 2


def test_side_obstacles_minimal_only_when_close():
    d = GuidanceDirector()
    far = [[obstacle(1.5, "person", E.OBSTACLE_LEFT)]] * 60
    assert run(d, far, motion=WALK) == []
    near = [[obstacle(0.6, "person", E.OBSTACLE_LEFT)]] * 60
    assert types(run(d, near, t0=10000, motion=WALK)) == [E.OBSTACLE_LEFT]


def test_unknown_motion_is_conservative():
    """Safari (no pose): treated as walking, critical obstacle still stops, once."""
    d = GuidanceDirector()
    ob = ev(E.OBSTACLE_AHEAD, Urgency.CRITICAL, requires_stop=True, object_class="person")
    said = run(d, [[ob]] * 30)
    assert len(said) == 1 and said[0][1].requires_stop


# ---------------------------------------------------------------- stairs (unchanged policy)
def test_stairs_up_coaching_sequence():
    d = GuidanceDirector()
    up = ev(E.STAIRS_UP, Urgency.HIGH, direction="UP")
    near = ev(E.STAIRS_START_NEAR, Urgency.CRITICAL, requires_stop=True, direction="UP",
              distance_m=1.2, distance_is_metric=True)
    frames = ([[ev(E.PATH_CENTERED)]] * 20
              + [[up, ev(E.PATH_CENTERED)]] * 70          # approaching, 7 s
              + [[up, near]] * 10                          # at the first step
              + [[up]] * 70                                # climbing
              + [[ev(E.STAIRS_END, Urgency.MEDIUM), ev(E.PATH_CENTERED)]] * 5
              + [[ev(E.PATH_CENTERED)]] * 30)
    said = types(run(d, frames, motion=WALK))
    i_up = said.index(E.STAIRS_UP)
    assert E.STAIRS_APPROACH_UP in said[i_up:]
    i_near = said.index(E.STAIRS_CLIMB_GUIDE)
    assert E.STAIRS_CONTINUE_UP in said[i_near:]
    i_end = said.index(E.STAIRS_END)
    assert i_up < i_near < i_end
    assert not any(s in (E.KEEP_STRAIGHT, E.GO_STRAIGHT) for s in said[i_up:i_end])


def test_stairs_down_is_immediate_and_critical():
    d = GuidanceDirector()
    run(d, [[ev(E.PATH_CENTERED)]] * 12, motion=WALK)  # just spoke "go straight"
    down = ev(E.STAIRS_DOWN, Urgency.CRITICAL, requires_stop=True, direction="DOWN")
    out = d.step([down], 1300, STILL)                   # within the gap, standing → still spoken
    assert out is not None and out.event_type == E.STAIRS_DOWN


# ---------------------------------------------------------------- helpers
def test_motion_tracker():
    m = MotionTracker()
    pose = lambda x, z: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, 1.4, z, 1]  # noqa: E731
    out = None
    for i in range(20):                                  # 1 m/s along -z
        out = m.update(pose(0.0, -0.1 * i), "normal", i * 100)
    assert out["moving"] and 0.8 < out["speed_mps"] < 1.2
    for i in range(20, 40):                              # stands still, hand jitter
        out = m.update(pose(0.01 * (i % 2), -1.9), "normal", i * 100)
    assert not out["moving"]
    assert m.update(None, None, 5000) is None
    assert m.update(pose(0, 0), "limited", 5100) is None


def test_scene_summary_reports_only_what_is_known():
    out = {"path": {"status": "CENTERED"},
           "obstacles": [{"class": "person", "position": "LEFT", "in_path": False, "distance_m": 1.24,
                          "distance_is_metric": True},
                         {"class": "chair", "position": "AHEAD", "in_path": True, "distance_m": 2.0,
                          "distance_is_metric": False}],
           "stairs": {"detected": False}}
    s = describe(out)
    assert "왼쪽 1.2미터 사람" in s and "앞 의자" in s and "2.0" not in s
    assert describe({"path": {"status": "LOST"}, "obstacles": [], "stairs": None}).startswith("가까운 장애물은 없습니다")
