"""Evaluate a detector on the 16-class safety subset (spec §14.1).

For the stock COCO-80 model, subset labels are remapped to COCO-80 indices and
validation is restricted to those classes, so base vs fine-tuned are compared on
identical images/labels.

    python evaluation/evaluate_detection.py --subset data/processed/coco_safety_yolo --weights yolo11n.pt --coco80
    python evaluation/evaluate_detection.py --subset ... --weights runs/detection/.../best.pt
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training.train_detection import per_class  # noqa: E402

COCO80_IDX = {"person": 0, "bicycle": 1, "car": 2, "motorcycle": 3, "bus": 5, "truck": 7,
              "traffic light": 9, "fire hydrant": 10, "stop sign": 11, "bench": 13, "backpack": 24,
              "handbag": 26, "suitcase": 28, "chair": 56, "potted plant": 58, "table": 60}


def build_coco80_view(subset, out):
    import yaml
    names = yaml.safe_load(open(os.path.join(subset, "data.yaml")))["names"]
    remap = {int(i): COCO80_IDX[n] for i, n in names.items()}
    os.makedirs(os.path.join(out, "labels", "val"), exist_ok=True)
    if not os.path.exists(os.path.join(out, "images")):
        os.makedirs(os.path.join(out, "images"), exist_ok=True)
        os.symlink(os.path.abspath(os.path.join(subset, "images", "val")), os.path.join(out, "images", "val"))
    src = os.path.join(subset, "labels", "val")
    for f in os.listdir(src):
        lines = []
        for l in open(os.path.join(src, f)):
            p = l.split()
            if p:
                lines.append(" ".join([str(remap[int(p[0])])] + p[1:]))
        open(os.path.join(out, "labels", "val", f), "w").write("\n".join(lines) + ("\n" if lines else ""))
    coco_names = __import__("ultralytics").YOLO("yolo11n.pt").names
    with open(os.path.join(out, "data.yaml"), "w") as f:
        f.write(f"path: {os.path.abspath(out)}\ntrain: images/val\nval: images/val\nnames:\n")
        for i in range(80):
            f.write(f"  {i}: {coco_names[i]}\n")
    return os.path.join(out, "data.yaml"), sorted(set(remap.values()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--coco80", action="store_true")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from ultralytics import YOLO
    data, classes = os.path.join(a.subset, "data.yaml"), None
    if a.coco80:
        data, classes = build_coco80_view(a.subset, a.subset.rstrip("/") + "_coco80view")
    m = YOLO(a.weights).val(data=data, split="val", imgsz=a.imgsz, device=0, classes=classes, plots=False,
                            project=os.environ.get("R", ".") + "/runs/detection", name="eval_tmp", exist_ok=True)
    rep = {"weights": a.weights, "data": data, "map50": float(m.box.map50), "map50_95": float(m.box.map),
           "precision": float(m.box.mp), "recall": float(m.box.mr), "per_class": per_class(m),
           "speed_ms": m.speed}
    out = a.out or f"evaluation/reports/detection_eval_{os.path.basename(a.weights).replace('.pt', '')}.json"
    json.dump(rep, open(out, "w"), indent=2)
    print(json.dumps({k: v for k, v in rep.items() if k != "per_class"}, indent=2))


if __name__ == "__main__":
    main()
