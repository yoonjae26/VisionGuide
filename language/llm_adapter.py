"""Small Korean LLM phrasing (EXAONE 3.5 2.4B Instruct baseline, spec §7) + output validator.

The LLM only receives the event JSON and may only rephrase it. Any output that
adds a distance, a stair direction, a side, or is too long is rejected → template.
"""
from __future__ import annotations

import json
import re
from typing import Optional

from language.event_schema import Event, EventType

SYSTEM_PROMPT = (
    "당신은 시각장애인 보행 보조 시스템의 음성 안내 문장 생성기입니다. "
    "입력된 이벤트 JSON에 있는 정보만 사용하여 한 문장 또는 두 문장의 짧은 한국어 안내를 만드세요. "
    "JSON에 없는 거리, 방향, 물체를 절대 추가하지 마세요. 방향과 위험 정보를 먼저 말하세요. "
    "안전하다고 단정하지 마세요."
)
INSTRUCTION = "다음 안전 이벤트를 시각장애인에게 짧고 명확한 한국어로 안내하라."

LEFT_WORDS = ("왼쪽", "좌측")
RIGHT_WORDS = ("오른쪽", "우측")
UP_WORDS = ("올라", "위로", "오르막")
DOWN_WORDS = ("내려", "아래로", "내리막")
REASSURE_WORDS = ("안전합니다", "안심", "괜찮습니다", "문제없")


def event_to_prompt_input(ev: Event) -> dict:
    d = {"event_type": ev.event_type.value, "urgency": ev.urgency.value}
    if ev.direction:
        d["direction"] = ev.direction
    if ev.distance_m is not None and ev.distance_is_metric:
        d["distance_m"] = round(ev.distance_m, 1)
    if ev.object_class:
        d["object"] = ev.object_class
    if ev.requires_stop:
        d["requires_stop"] = True
    return d


def validate(text: str, ev: Event, max_chars: int = 60) -> bool:
    t = text.strip()
    if not t or len(t) > max_chars or "\n" in t:
        return False
    if not re.search(r"[가-힣]", t) or re.search(r"[A-Za-z]{3,}", t):
        return False
    has_dist = ev.distance_m is not None and ev.distance_is_metric
    if re.search(r"\d", t) and not has_dist:
        return False                         # invented distance
    if has_dist:
        nums = [float(n) for n in re.findall(r"\d+(?:\.\d+)?", t)]
        if any(abs(n - ev.distance_m) > 0.6 for n in nums):
            return False                     # wrong distance
    et = ev.event_type
    if any(w in t for w in UP_WORDS) and et not in (EventType.STAIRS_UP,):
        return False
    if any(w in t for w in DOWN_WORDS) and et not in (EventType.STAIRS_DOWN,):
        return False
    left_ok = et in (EventType.MOVE_LEFT, EventType.OBSTACLE_LEFT, EventType.OFF_ROUTE_LEFT) or ev.direction == "LEFT"
    right_ok = et in (EventType.MOVE_RIGHT, EventType.OBSTACLE_RIGHT, EventType.OFF_ROUTE_RIGHT) or ev.direction == "RIGHT"
    if any(w in t for w in LEFT_WORDS) and not left_ok:
        return False
    if any(w in t for w in RIGHT_WORDS) and not right_ok:
        return False
    if any(w in t for w in REASSURE_WORDS):
        return False
    if et.value.startswith("STAIRS") and "계단" not in t:
        return False
    return True


class KoreanGuidanceLLM:
    def __init__(self, model_id: str = "LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct", device: str = "cuda",
                 adapter: Optional[str] = None, max_new_tokens: int = 48):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16).to(device).eval()
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter).eval()
        self.device, self.max_new_tokens = device, max_new_tokens

    def build_messages(self, ev: Event) -> list[dict]:
        user = f"{INSTRUCTION}\n입력: {json.dumps(event_to_prompt_input(ev), ensure_ascii=False)}"
        return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]

    def raw_generate(self, ev: Event) -> str:
        import torch
        enc = self.tok.apply_chat_template(self.build_messages(ev), add_generation_prompt=True,
                                           return_tensors="pt", return_dict=True).to(self.device)
        n = enc["input_ids"].shape[1]
        with torch.inference_mode():
            out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      eos_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0, n:], skip_special_tokens=True).strip()

    def generate(self, ev: Event) -> Optional[str]:
        text = self.raw_generate(ev)
        return text if validate(text, ev) else None
