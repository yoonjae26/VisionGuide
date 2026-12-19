"""Fixed Korean guidance phrases (spec §11.3). Default and fallback path for all events.

Rules:
- Distance is spoken only if the event carries a metric distance.
- Stair direction is spoken only for STAIRS_UP / STAIRS_DOWN.
- Direction/danger comes first, short sentences.
"""
from __future__ import annotations

from typing import Optional

from language.event_schema import Event, EventType

PHRASES: dict[EventType, str] = {
    EventType.PATH_CENTERED: "현재 보행 가능 영역 안에 있습니다.",
    EventType.MOVE_LEFT: "왼쪽으로 조금 이동해 주세요.",
    EventType.MOVE_RIGHT: "오른쪽으로 조금 이동해 주세요.",
    EventType.PATH_NARROWING: "앞쪽 보행로가 좁아집니다.",
    EventType.PATH_LOST: "보행 경로를 확인하기 어렵습니다. 잠시 멈춰 주세요.",
    EventType.OBSTACLE_AHEAD: "앞에 장애물이 있습니다.",
    EventType.OBSTACLE_LEFT: "왼쪽에 장애물이 있습니다.",
    EventType.OBSTACLE_RIGHT: "오른쪽에 장애물이 있습니다.",
    EventType.STAIRS_UP: "앞에 위로 올라가는 계단이 있습니다.",
    EventType.STAIRS_DOWN: "앞에 아래로 내려가는 계단이 있습니다.",
    EventType.STAIRS_UNKNOWN: "앞에 계단으로 보이는 구조물이 있습니다. 잠시 멈춰 주세요.",
    EventType.STAIRS_START_NEAR: "계단 시작 지점에 가까워졌습니다. 잠시 멈춰 주세요.",
    EventType.STAIRS_END: "계단이 끝난 것으로 확인됩니다. 주변을 확인해 주세요.",
    EventType.DOOR_AHEAD: "앞에 문이 있습니다.",
    EventType.ELEVATOR_AHEAD: "앞에 엘리베이터가 있습니다.",
    EventType.OFF_ROUTE_LEFT: "경로에서 벗어나고 있습니다. 왼쪽으로 방향을 바꿔 주세요.",
    EventType.OFF_ROUTE_RIGHT: "경로에서 벗어나고 있습니다. 오른쪽으로 방향을 바꿔 주세요.",
    EventType.ON_ROUTE: "경로를 따라 이동하고 있습니다.",
    EventType.WAYPOINT_REACHED: "다음 지점에 도착했습니다.",
    EventType.CAMERA_BLOCKED: "카메라 시야를 확인해 주세요.",
    EventType.DEPTH_UNAVAILABLE: "거리를 확인할 수 없습니다.",
    EventType.LOCALIZATION_LOST: "현재 위치를 확인할 수 없습니다.",
    EventType.SERVER_DISCONNECTED: "서버 연결이 끊겼습니다. 안내를 사용할 수 없습니다. 잠시 멈춰 주세요.",
    EventType.STOP_AND_CHECK: "잠시 멈춰 주세요. 주변을 확인해 주세요.",
    # navigator coaching
    EventType.GO_STRAIGHT: "앞으로 직진하세요.",
    EventType.KEEP_STRAIGHT: "계속 직진하세요.",
    EventType.BACK_ON_TRACK: "좋습니다. 그대로 직진하세요.",
    EventType.PATH_RECOVERED: "보행 경로를 다시 찾았습니다. 앞으로 직진하세요.",
    EventType.STAIRS_APPROACH_UP: "올라가는 계단에 다가가고 있습니다. 천천히 걸으며 발끝으로 첫 계단을 확인하세요.",
    EventType.STAIRS_APPROACH_DOWN: "내려가는 계단에 다가가고 있습니다. 아주 천천히 걸으며 발끝으로 계단 끝을 확인하세요.",
    EventType.STAIRS_CLIMB_GUIDE: "계단 바로 앞입니다. 멈추고 난간을 잡으세요. 한 계단씩 올라가세요.",
    EventType.STAIRS_DESCEND_GUIDE: "계단 바로 앞입니다. 멈추고 난간을 잡으세요. 발끝으로 계단 끝을 확인하며 한 계단씩 내려가세요.",
    EventType.STAIRS_CONTINUE_UP: "계속 한 계단씩 올라가세요. 난간을 잡으세요.",
    EventType.STAIRS_CONTINUE_DOWN: "천천히 한 계단씩 내려가세요. 난간을 잡으세요.",
}

OBJECT_KO = {
    "person": "사람", "bicycle": "자전거", "motorcycle": "오토바이", "car": "자동차",
    "bus": "버스", "truck": "트럭", "chair": "의자", "bench": "벤치", "dining table": "책상",
    "table": "책상", "backpack": "가방", "handbag": "가방", "suitcase": "여행 가방",
    "potted plant": "화분", "traffic light": "신호등", "stop sign": "표지판",
    "fire hydrant": "소화전", "trash_bin": "쓰레기통", "pole": "기둥", "signboard": "표지판",
    "door": "문", "glass_door": "유리문", "fire_extinguisher": "소화기",
    "construction_barrier": "공사 장애물", "low_obstacle": "낮은 장애물",
    "overhead_obstacle": "머리 높이 장애물", "dog": "개", "umbrella": "우산",
    # AIHub 인도보행 bbox classes
    "barricade": "바리케이드", "bollard": "볼라드", "kiosk": "키오스크", "movable_signage": "입간판",
    "parking_meter": "주차 정산기", "power_controller": "분전함", "scooter": "킥보드", "stop": "정류장 표지",
    "stroller": "유모차", "traffic_light_controller": "신호 제어함", "traffic_sign": "표지판",
    "tree_trunk": "나무", "wheelchair": "휠체어", "carrier": "카트", "cat": "고양이",
    "potted_plant": "화분", "fire_hydrant": "소화전", "traffic_light": "신호등",
    # indoor COCO classes
    "bed": "침대", "couch": "소파", "tv": "TV", "refrigerator": "냉장고", "toilet": "변기", "sink": "세면대",
    "oven": "오븐", "microwave": "전자레인지", "laptop": "노트북", "vase": "꽃병", "bottle": "병",
}

_SIDE_KO = {"LEFT": "왼쪽", "RIGHT": "오른쪽", "AHEAD": "앞"}


def format_distance(d: float) -> str:
    if d < 1.0:
        return "1미터 이내"
    return f"약 {round(d * 2) / 2:g}미터"


# Navigator style (GuidanceDirector sets extra["short"]): as few syllables as possible, because every
# second of speech is a second the user cannot hear the environment (traffic, footsteps, cane taps).
SHORT_PHRASES = {
    EventType.GO_STRAIGHT: "앞으로 직진하세요.",
    EventType.KEEP_STRAIGHT: "계속 직진.",
    EventType.BACK_ON_TRACK: "좋습니다.",
    EventType.PATH_RECOVERED: "길을 다시 찾았습니다.",
    EventType.MOVE_LEFT: "조금 왼쪽으로.",
    EventType.MOVE_RIGHT: "조금 오른쪽으로.",
    EventType.PATH_LOST: "길이 잘 보이지 않습니다. 천천히 가세요.",
}


def _render_short(ev: Event, dist: Optional[str]) -> Optional[str]:
    et = ev.event_type
    if et in (EventType.OBSTACLE_AHEAD, EventType.OBSTACLE_LEFT, EventType.OBSTACLE_RIGHT):
        name = OBJECT_KO.get(ev.object_class or "", "장애물")
        if et == EventType.OBSTACLE_AHEAD:
            if ev.requires_stop:
                return f"멈추세요. 앞에 {name}, {dist}." if dist else f"멈추세요. 앞에 {name}."
            return f"앞 {dist}, {name}." if dist else f"앞에 {name}."
        side = "왼쪽" if et == EventType.OBSTACLE_LEFT else "오른쪽"
        return f"{side} {dist}, {name}." if dist else f"{side}에 {name}."
    return SHORT_PHRASES.get(et)


def render(ev: Event) -> str:
    """Event → short Korean sentence. Never adds info not present in the event."""
    et = ev.event_type
    dist = format_distance(ev.distance_m) if (ev.distance_m is not None and ev.distance_is_metric) else None
    if ev.extra.get("short"):
        s = _render_short(ev, dist)
        if s:
            return s

    if et in (EventType.OBSTACLE_AHEAD, EventType.OBSTACLE_LEFT, EventType.OBSTACLE_RIGHT):
        side = {EventType.OBSTACLE_AHEAD: "AHEAD", EventType.OBSTACLE_LEFT: "LEFT",
                EventType.OBSTACLE_RIGHT: "RIGHT"}[et]
        name = OBJECT_KO.get(ev.object_class or "", "장애물")
        where = "앞" if side == "AHEAD" else f"{_SIDE_KO[side]} 앞"
        loc = f"{where} {dist}에" if dist else f"{where}에"
        s = f"{loc} {name}{_josa(name)} 있습니다."
        if et == EventType.OBSTACLE_AHEAD and ev.requires_stop:
            s += " 잠시 멈춰 주세요."
        return s

    if et in (EventType.STAIRS_UP, EventType.STAIRS_DOWN) and dist:
        d = "위로 올라가는" if et == EventType.STAIRS_UP else "아래로 내려가는"
        return f"앞 {dist}에 {d} 계단이 있습니다."
    if et == EventType.STAIRS_UNKNOWN and dist:
        return f"앞 {dist}에 계단으로 보이는 구조물이 있습니다. 잠시 멈춰 주세요."
    return PHRASES[et]


def _josa(word: str) -> str:
    """이/가 particle selection by final consonant."""
    if not word:
        return "이"
    ch = word[-1]
    code = ord(ch) - 0xAC00
    if 0 <= code < 11172:
        return "이" if code % 28 else "가"
    return "이"


def render_or_none(ev: Optional[Event]) -> Optional[str]:
    return render(ev) if ev else None
