"""Event → Korean text. Templates by default; LLM only for non-critical events, with validation."""
from __future__ import annotations

from typing import Optional

from language.event_schema import Event
from language.korean_templates import render


class GuidanceGenerator:
    def __init__(self, use_llm: bool = False, llm_model: Optional[str] = None):
        self.llm = None
        if use_llm and llm_model:
            from language.llm_adapter import KoreanGuidanceLLM
            self.llm = KoreanGuidanceLLM(llm_model)

    def __call__(self, ev: Event) -> tuple[str, str]:
        template = render(ev)
        if ev.is_critical or self.llm is None:
            return template, "template"
        out = self.llm.generate(ev)
        if out is None:  # rejected by validator → fallback (spec §7.4-5)
            return template, "template_fallback"
        return out, "llm"
