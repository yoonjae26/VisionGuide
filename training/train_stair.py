"""Stage-2 stair boundary detector: YOLO11-pose, one instance per stair edge (2 keypoints).

Usage (GPU server):
    CUDA_VISIBLE_DEVICES=0 python training/train_stair.py --config configs/stair.yaml
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stair.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    tc = cfg["boundary"]

    import torch
    from ultralytics import YOLO

    model = YOLO(tc["base_model"])
    t0 = time.time()
    model.train(data=tc["data"], epochs=tc["epochs"], imgsz=tc["imgsz"], batch=tc["batch"],
                device=tc.get("device", 0), workers=tc.get("workers", 16), seed=tc.get("seed", 0),
                project=tc["project"], name=tc["name"], exist_ok=True, patience=tc.get("patience", 40),
                optimizer=tc.get("optimizer", "auto"), lr0=tc.get("lr0", 0.01),
                fliplr=0.5, mosaic=tc.get("mosaic", 1.0), degrees=tc.get("degrees", 5.0),
                hsv_v=tc.get("hsv_v", 0.5), cos_lr=True, plots=True, deterministic=True)
    run_dir = os.path.join(tc["project"], tc["name"])
    best = os.path.join(run_dir, "weights", "best.pt")

    res = {}
    for split in ("val", "test"):
        m = YOLO(best).val(data=tc["data"], split=split, imgsz=tc["imgsz"], device=tc.get("device", 0),
                           project=tc["project"], name=f"{tc['name']}_eval_{split}", exist_ok=True, plots=True)
        res[split] = {"box_map50": float(m.box.map50), "box_map50_95": float(m.box.map),
                      "pose_map50": float(m.pose.map50), "pose_map50_95": float(m.pose.map),
                      "box_precision": float(m.box.mp), "box_recall": float(m.box.mr),
                      "per_class_box_map50_95": {m.names[i]: float(v) for i, v in enumerate(m.box.maps)}}
    record = {
        "module": "stair_boundary", "base_model": tc["base_model"], "checkpoint": best,
        "checkpoint_sha256": sha256(best), "data": tc["data"], "config": tc,
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "python": platform.python_version(),
        "train_time_min": round((time.time() - t0) / 60, 1), "metrics": res,
        "license": "data: CC BY 4.0 (Mendeley p28ncjnvgk v2); model: Ultralytics AGPL-3.0",
    }
    os.makedirs("evaluation/reports", exist_ok=True)
    out = f"evaluation/reports/stair_boundary_{tc['name']}.json"
    json.dump(record, open(out, "w"), indent=2)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
