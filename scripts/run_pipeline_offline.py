"""Run the full pipeline on an image folder or a video (no phone needed).

Writes overlay images/video, a JSONL log per frame (F-10) and a latency summary.

    python scripts/run_pipeline_offline.py --input <dir|video> --out <dir> [--config configs/deployment.yaml]
        [--max-frames 200] [--fps 10]
"""
import argparse
import glob
import json
import os
import statistics
import sys
import time

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference.pipeline import PipelineConfig, VisionGuidePipeline  # noqa: E402
from inference.visualize import render_overlay  # noqa: E402


def frames(src, max_frames, step):
    if os.path.isdir(src):
        files = sorted(f for e in ("jpg", "jpeg", "png") for f in glob.glob(os.path.join(src, f"*.{e}")))
        for i, f in enumerate(files[::step][:max_frames]):
            img = cv2.imread(f)
            if img is not None:
                yield i, os.path.basename(f), img
    else:
        cap = cv2.VideoCapture(src)
        i = n = 0
        while n < max_frames:
            ok, img = cap.read()
            if not ok:
                break
            if i % step == 0:
                yield n, f"frame_{i:06d}", img
                n += 1
            i += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/deployment.yaml")
    ap.add_argument("--max-frames", type=int, default=200)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--fps", type=float, default=10.0, help="simulated capture rate for timestamps")
    ap.add_argument("--no-vis", action="store_true")
    a = ap.parse_args()

    cfg = PipelineConfig.from_yaml(a.config) if os.path.exists(a.config) else PipelineConfig()
    pipe = VisionGuidePipeline(cfg)
    os.makedirs(os.path.join(a.out, "overlay"), exist_ok=True)
    log = open(os.path.join(a.out, "frames.jsonl"), "w", encoding="utf-8")
    writer = None
    is_video = not os.path.isdir(a.input)
    t_sim = int(time.time() * 1000)
    totals, per_mod, spoken = [], {}, []

    for n, name, bgr in frames(a.input, a.max_frames, a.step):
        if bgr.shape[1] != a.width:
            s = a.width / bgr.shape[1]
            bgr = cv2.resize(bgr, (a.width, int(bgr.shape[0] * s)))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        ts = t_sim + int(n * 1000 / a.fps)
        out = pipe.process(rgb, n, timestamp_ms=ts)
        if n >= 3:  # skip warm-up frames in latency stats
            totals.append(out["processing_ms"])
            for k, v in out["timings"].items():
                per_mod.setdefault(k, []).append(v)
        if out.get("guidance"):
            spoken.append({"frame": n, "name": name, **{k: out["guidance"][k] for k in ("event_type", "text")}})
        rec = {k: v for k, v in out.items() if not k.startswith("_")}
        rec["name"] = name
        log.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if not a.no_vis:
            vis = render_overlay(rgb, out)
            if is_video:
                if writer is None:
                    writer = cv2.VideoWriter(os.path.join(a.out, "overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                             a.fps, (vis.shape[1], vis.shape[0]))
                writer.write(vis)
            else:
                cv2.imwrite(os.path.join(a.out, "overlay", os.path.splitext(name)[0] + ".jpg"), vis)
    log.close()
    if writer:
        writer.release()

    def stats(v):
        v = sorted(v)
        return {"mean": round(statistics.mean(v), 1), "p50": round(v[len(v) // 2], 1),
                "p95": round(v[max(0, int(0.95 * len(v)) - 1)], 1)} if v else None

    summary = {"input": a.input, "frames": len(totals) + 3, "config": cfg.__dict__,
               "total_ms": stats(totals), "modules_ms": {k: stats(v) for k, v in per_mod.items()},
               "announcements": spoken[:200]}
    import torch
    summary["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    summary["max_mem_mb"] = round(torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else None
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in summary.items() if k != "announcements"}, indent=2, ensure_ascii=False))
    print("announcements:", len(spoken))
    for s in spoken[:15]:
        print(s)


if __name__ == "__main__":
    main()
