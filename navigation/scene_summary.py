"""On-demand scene description ("what is around me now?"), triggered by the user (double tap).

Speaking only when asked is what keeps the automatic channel quiet: the user pulls detail when
they want it instead of the app pushing it all the time. Like the templates, this only reports
what the current frame result contains (metric distances only when they come from LiDAR).
"""
from __future__ import annotations

from typing import Optional

from language.korean_templates import OBJECT_KO

_PATH_KO = {"CENTERED": "앞으로 걸을 수 있는 길이 있습니다.",
            "MOVE_LEFT": "길이 조금 왼쪽에 있습니다.",
            "MOVE_RIGHT": "길이 조금 오른쪽에 있습니다."}
_POS_KO = {"AHEAD": "앞", "LEFT": "왼쪽", "RIGHT": "오른쪽"}


def _dist(o: dict) -> Optional[str]:
    d = o.get("distance_m")
    if d is None or not o.get("distance_is_metric"):
        return None
    return f"{d:.1f}미터"


def describe(out: dict, max_objects: int = 3) -> str:
    if out.get("camera_blocked"):
        return "카메라가 가려져 있습니다."
    parts = []
    st = out.get("stairs") or {}
    if st.get("detected"):
        d = {"UP": "올라가는 계단", "DOWN": "내려가는 계단"}.get(st.get("direction"), "계단")
        dist = _dist(st)
        parts.append(f"앞 {dist}에 {d}이 있습니다." if dist else f"앞에 {d}이 있습니다.")

    obs = sorted(out.get("obstacles") or [],
                 key=lambda o: (o.get("distance_m") if o.get("distance_m") is not None else 99.0))
    said = []
    for o in obs[:max_objects]:
        name = OBJECT_KO.get(o.get("class") or "", "장애물")
        pos = "앞" if o.get("in_path") else _POS_KO.get(o.get("position"), "앞")
        dist = _dist(o)
        said.append(f"{pos} {dist} {name}" if dist else f"{pos} {name}")
    if said:
        parts.append(", ".join(said) + ".")

    status = (out.get("path") or {}).get("status")
    parts.append(_PATH_KO.get(status, "걸을 수 있는 길이 잘 보이지 않습니다."))
    if not said and not st.get("detected"):
        parts.insert(0, "가까운 장애물은 없습니다.")
    return " ".join(parts)
