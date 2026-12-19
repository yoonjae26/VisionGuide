"""Evaluate Korean guidance generation (spec §14.7): base vs LoRA vs template.

Metrics: validator pass rate (= no unsupported claims / wrong direction / invented
distance), unsupported-claim rate, event keyword correctness, char length, latency.

    CUDA_VISIBLE_DEVICES=0 python evaluation/evaluate_korean_guidance.py \
        --data data/processed/korean_guidance/test.jsonl [--adapter runs/.../best_adapter]
"""
import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from language.event_schema import Event  # noqa: E402
from language.korean_templates import render  # noqa: E402
from language.llm_adapter import KoreanGuidanceLLM, validate  # noqa: E402

KEYWORDS = {"STAIRS": "계단", "OBSTACLE": "있습니다", "MOVE_LEFT": "왼쪽", "MOVE_RIGHT": "오른쪽",
            "DOOR": "문", "ELEVATOR": "엘리베이터", "CAMERA": "카메라", "LOCALIZATION": "위치",
            "DEPTH": "거리", "PATH_LOST": "멈춰"}


def keyword_ok(text, et):
    for k, w in KEYWORDS.items():
        if et.startswith(k) and w not in text:
            return False
    return True


def evaluate(gen_fn, rows, name):
    res, lat, lens, ok, kw = [], [], [], 0, 0
    for r in rows:
        ev = Event.from_dict(r["event"])
        t = time.perf_counter()
        out = gen_fn(ev)
        lat.append((time.perf_counter() - t) * 1000)
        v = validate(out, ev)
        k = keyword_ok(out, ev.event_type.value)
        ok += v
        kw += k
        lens.append(len(out))
        res.append({"input": r["input"], "ref": r["output"], "out": out, "valid": v, "keyword_ok": k})
    n = len(rows)
    summary = {"name": name, "n": n, "validator_pass_rate": round(ok / n, 4),
               "unsupported_or_invalid_rate": round(1 - ok / n, 4), "keyword_correct_rate": round(kw / n, 4),
               "mean_chars": round(statistics.mean(lens), 1), "max_chars": max(lens),
               "latency_ms_p50": round(statistics.median(lat), 1),
               "latency_ms_p95": round(sorted(lat)[int(0.95 * n) - 1], 1)}
    return summary, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--base", default="LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--out", default="evaluation/reports/korean_guidance_eval.json")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    if a.limit:
        rows = rows[:a.limit]

    report = {}
    s, _ = evaluate(render, rows, "template")
    report["template"] = s
    base = KoreanGuidanceLLM(a.base)
    s, det = evaluate(base.raw_generate, rows, "base_llm")
    report["base_llm"], report["base_llm_samples"] = s, det[:30]
    if a.adapter:
        del base
        import torch
        torch.cuda.empty_cache()
        ft = KoreanGuidanceLLM(a.base, adapter=a.adapter)
        s, det = evaluate(ft.raw_generate, rows, "lora_llm")
        report["lora_llm"], report["lora_llm_samples"] = s, det[:30]
        report["lora_llm_failures"] = [d for d in det if not d["valid"]][:30]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(report, open(a.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in report.items() if not k.endswith(("samples", "failures"))},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
