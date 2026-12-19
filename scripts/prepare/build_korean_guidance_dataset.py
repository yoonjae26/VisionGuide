"""Build the Korean guidance SFT dataset (spec §7.3).

Each example: instruction + event JSON input → one short Korean sentence that uses
ONLY the information in the event. Paraphrase pools give variety; every output is
checked with the same validator used at runtime (language/llm_adapter.validate).

Usage: python build_korean_guidance_dataset.py --out data/processed/korean_guidance --n 2000
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from language.event_schema import Event, EventType, Urgency  # noqa: E402
from language.korean_templates import OBJECT_KO, _josa, format_distance  # noqa: E402
from language.llm_adapter import INSTRUCTION, event_to_prompt_input, validate  # noqa: E402

P = {
    EventType.PATH_CENTERED: ["현재 보행 가능 영역 안에 있습니다.", "보행로 안쪽으로 이동하고 있습니다.",
                              "현재 보행 영역의 가운데에 있습니다.", "보행로 안에서 이동 중입니다."],
    EventType.MOVE_LEFT: ["왼쪽으로 조금 이동해 주세요.", "조금 왼쪽으로 붙어 주세요.",
                          "보행로가 왼쪽에 있습니다. 왼쪽으로 조금 이동해 주세요.", "왼쪽으로 살짝 이동해 주세요."],
    EventType.MOVE_RIGHT: ["오른쪽으로 조금 이동해 주세요.", "조금 오른쪽으로 붙어 주세요.",
                           "보행로가 오른쪽에 있습니다. 오른쪽으로 조금 이동해 주세요.", "오른쪽으로 살짝 이동해 주세요."],
    EventType.PATH_NARROWING: ["앞쪽 보행로가 좁아집니다.", "앞에서 길이 좁아집니다. 천천히 이동해 주세요."],
    EventType.PATH_LOST: ["보행 경로를 확인하기 어렵습니다. 잠시 멈춰 주세요.",
                          "길을 확인할 수 없습니다. 잠시 멈춰 주세요.", "보행로가 확인되지 않습니다. 멈추고 주변을 확인해 주세요."],
    EventType.STAIRS_UNKNOWN: ["앞에 계단으로 보이는 구조물이 있습니다. 잠시 멈춰 주세요.",
                               "앞에 계단이 있을 수 있습니다. 멈추고 확인해 주세요."],
    EventType.STAIRS_START_NEAR: ["계단 시작 지점에 가까워졌습니다. 잠시 멈춰 주세요.",
                                  "곧 계단이 시작됩니다. 잠시 멈춰 주세요."],
    EventType.STAIRS_END: ["계단이 끝난 것으로 확인됩니다. 주변을 확인해 주세요.",
                           "계단이 끝났습니다. 주변을 확인하고 이동해 주세요."],
    EventType.DOOR_AHEAD: ["앞에 문이 있습니다.", "전방에 문이 있습니다."],
    EventType.ELEVATOR_AHEAD: ["앞에 엘리베이터가 있습니다.", "전방에 엘리베이터가 있습니다."],
    EventType.OFF_ROUTE_LEFT: ["경로에서 벗어나고 있습니다. 왼쪽으로 방향을 바꿔 주세요.",
                               "경로를 벗어났습니다. 왼쪽으로 돌아 주세요."],
    EventType.OFF_ROUTE_RIGHT: ["경로에서 벗어나고 있습니다. 오른쪽으로 방향을 바꿔 주세요.",
                                "경로를 벗어났습니다. 오른쪽으로 돌아 주세요."],
    EventType.ON_ROUTE: ["경로를 따라 이동하고 있습니다.", "올바른 경로로 가고 있습니다."],
    EventType.WAYPOINT_REACHED: ["다음 지점에 도착했습니다.", "경유 지점에 도착했습니다."],
    EventType.CAMERA_BLOCKED: ["카메라 시야를 확인해 주세요.", "카메라가 가려져 있습니다. 시야를 확인해 주세요."],
    EventType.DEPTH_UNAVAILABLE: ["거리를 확인할 수 없습니다.", "현재 거리 정보를 사용할 수 없습니다."],
    EventType.LOCALIZATION_LOST: ["현재 위치를 확인할 수 없습니다.", "위치 추적이 끊겼습니다. 잠시 멈춰 주세요."],
    EventType.STOP_AND_CHECK: ["잠시 멈춰 주세요. 주변을 확인해 주세요.", "멈추고 주변을 확인해 주세요."],
}
OBJ_CLASSES = ["person", "bicycle", "chair", "bench", "car", "motorcycle", "pole", "trash_bin",
               "signboard", "suitcase", "potted plant", "construction_barrier", "low_obstacle",
               "overhead_obstacle", "fire_extinguisher", "backpack", None]


def obstacle_text(side, name, dist, stop, rng):
    loc_word = {"AHEAD": rng.choice(["앞", "정면"]), "LEFT": rng.choice(["왼쪽 앞", "왼쪽"]),
                "RIGHT": rng.choice(["오른쪽 앞", "오른쪽"])}[side]
    loc = f"{loc_word} {format_distance(dist)}에" if dist is not None else f"{loc_word}에"
    s = f"{loc} {name}{_josa(name)} 있습니다."
    if stop:
        s += rng.choice([" 잠시 멈춰 주세요.", " 멈춰 주세요."])
    elif side != "AHEAD" and rng.random() < 0.3:
        s += " 조심해 주세요."
    return s


def stairs_text(direction, dist, rng):
    d = "위로 올라가는" if direction == "UP" else "아래로 내려가는"
    if dist is not None:
        return f"앞 {format_distance(dist)}에 {d} 계단이 있습니다." + (" 잠시 멈춰 주세요." if direction == "DOWN" else "")
    return rng.choice([f"앞에 {d} 계단이 있습니다.", f"전방에 {d} 계단이 있습니다."]) + (
        " 잠시 멈춰 주세요." if direction == "DOWN" else rng.choice(["", " 조심해서 이동해 주세요."]))


def sample(rng):
    et = rng.choice(list(EventType) + [EventType.OBSTACLE_AHEAD, EventType.OBSTACLE_LEFT,
                                       EventType.OBSTACLE_RIGHT, EventType.STAIRS_UP, EventType.STAIRS_DOWN] * 2)
    if et == EventType.SERVER_DISCONNECTED:
        et = EventType.STOP_AND_CHECK
    metric = rng.random() < 0.5
    dist = round(rng.uniform(0.6, 5.0), 1) if metric else None
    if et in (EventType.OBSTACLE_AHEAD, EventType.OBSTACLE_LEFT, EventType.OBSTACLE_RIGHT):
        side = {EventType.OBSTACLE_AHEAD: "AHEAD", EventType.OBSTACLE_LEFT: "LEFT", EventType.OBSTACLE_RIGHT: "RIGHT"}[et]
        cls = rng.choice(OBJ_CLASSES)
        stop = et == EventType.OBSTACLE_AHEAD and (dist is not None and dist < 1.2 or rng.random() < 0.2)
        ev = Event(et, round(rng.uniform(0.5, 0.99), 2), ["object_detector"],
                   Urgency.CRITICAL if stop else Urgency.HIGH, direction=side, distance_m=dist,
                   distance_is_metric=metric, object_class=cls, requires_stop=stop)
        out = obstacle_text(side, OBJECT_KO.get(cls or "", "장애물"), dist, stop, rng)
    elif et in (EventType.STAIRS_UP, EventType.STAIRS_DOWN):
        d = "UP" if et == EventType.STAIRS_UP else "DOWN"
        ev = Event(et, round(rng.uniform(0.7, 0.99), 2), ["stair_detector", "stair_geometry"], Urgency.HIGH,
                   direction=d, distance_m=dist, distance_is_metric=metric, requires_stop=d == "DOWN")
        out = stairs_text(d, dist, rng)
    else:
        ev = Event(et, round(rng.uniform(0.5, 0.99), 2), ["engine"], rng.choice(list(Urgency)))
        out = rng.choice(P[et])
        if et == EventType.STAIRS_UNKNOWN and metric:
            ev.distance_m, ev.distance_is_metric = dist, True
            out = f"앞 {format_distance(dist)}에 계단으로 보이는 구조물이 있습니다. 잠시 멈춰 주세요."
    return ev, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/processed/korean_guidance")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    rows, rejected, seen = [], 0, set()
    while len(rows) < a.n:
        ev, out = sample(rng)
        inp = event_to_prompt_input(ev)
        key = json.dumps(inp, sort_keys=True, ensure_ascii=False) + out
        if key in seen:
            continue
        seen.add(key)
        if not validate(out, ev):
            rejected += 1
            continue
        rows.append({"instruction": INSTRUCTION, "input": inp, "output": out, "event": ev.to_dict()})
    rng.shuffle(rows)
    n_test, n_val = int(0.1 * len(rows)), int(0.1 * len(rows))
    splits = {"test": rows[:n_test], "val": rows[n_test:n_test + n_val], "train": rows[n_test + n_val:]}
    os.makedirs(a.out, exist_ok=True)
    for k, v in splits.items():
        with open(os.path.join(a.out, f"{k}.jsonl"), "w", encoding="utf-8") as f:
            for r in v:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print({k: len(v) for k, v in splits.items()}, "rejected_by_validator:", rejected)


if __name__ == "__main__":
    main()
