"""Obstacle detector fine-tuning (spec §8.1-B): COCO-pretrained YOLO11 → safety-class subset.

Records mAP50, mAP50-95, per-class precision/recall and false-negative rate (1 - recall).

    CUDA_VISIBLE_DEVICES=0 python training/train_detection.py --config configs/detection.yaml
"""
import argparse
import hashlib
import json
import os
import time

import yaml


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def per_class(m):
    out = {}
    for i, c in enumerate(m.box.ap_class_index):
        p, r, ap50, ap = m.box.class_result(i)
        out[m.names[int(c)]] = {"precision": round(float(p), 4), "recall": round(float(r), 4),
                                "fn_rate": round(1 - float(r), 4), "map50": round(float(ap50), 4),
                                "map50_95": round(float(ap), 4)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/detection.yaml")
    a = ap.parse_args()
    c = yaml.safe_load(open(a.config))
    import torch
    from ultralytics import YOLO

    rec = {"module": "obstacle_detection", "base_model": c["base_model"], "data": c["data"], "config": c,
           "gpu": torch.cuda.get_device_name(0), "license": "COCO annotations CC BY 4.0 (images: Flickr terms); "
           "Ultralytics AGPL-3.0"}
    t0 = time.time()
    model = YOLO(c["base_model"])
    model.train(data=c["data"], epochs=c["epochs"], imgsz=c["imgsz"], batch=c["batch"], device=c.get("device", 0),
                workers=c.get("workers", 16), seed=c.get("seed", 0), project=c["project"], name=c["name"],
                exist_ok=True, patience=c.get("patience", 20), cos_lr=True, close_mosaic=10,
                hsv_v=c.get("hsv_v", 0.5), degrees=c.get("degrees", 3.0), perspective=c.get("perspective", 0.0005),
                deterministic=True)
    best = os.path.join(c["project"], c["name"], "weights", "best.pt")
    m = YOLO(best).val(data=c["data"], split="val", imgsz=c["imgsz"], device=c.get("device", 0),
                       project=c["project"], name=c["name"] + "_eval", exist_ok=True)
    rec.update(checkpoint=best, checkpoint_sha256=sha256(best), train_time_min=round((time.time() - t0) / 60, 1),
               metrics={"map50": float(m.box.map50), "map50_95": float(m.box.map),
                        "precision": float(m.box.mp), "recall": float(m.box.mr), "per_class": per_class(m)})
    os.makedirs("evaluation/reports", exist_ok=True)
    out = f"evaluation/reports/detection_{c['name']}.json"
    json.dump(rec, open(out, "w"), indent=2)
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
