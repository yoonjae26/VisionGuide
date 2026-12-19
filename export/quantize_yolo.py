"""YOLO export + quantization benchmark (spec §9.1, Task 7).

For one checkpoint: PyTorch FP16 baseline → ONNX → TensorRT FP16 → TensorRT INT8 (PTQ with
calibration images from the training set). Each format is re-validated on the same split so
metric regression is measured, not assumed.

    python export/quantize_yolo.py --weights runs/stair/.../best.pt --data <data.yaml> --split test \
        --imgsz 512 --name stair_v2 [--classes 0 1 ...]
"""
import argparse
import json
import os
import shutil
import time


def metrics(m, task):
    out = {"speed_ms": {k: round(v, 3) for k, v in m.speed.items()}}
    out.update(box_map50=round(float(m.box.map50), 4), box_map50_95=round(float(m.box.map), 4),
               box_recall=round(float(m.box.mr), 4), box_precision=round(float(m.box.mp), 4))
    if task == "pose":
        out.update(pose_map50=round(float(m.pose.map50), 4), pose_map50_95=round(float(m.pose.map), 4))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--name", required=True)
    ap.add_argument("--classes", type=int, nargs="*", default=None)
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()
    from ultralytics import YOLO

    out_dir = a.out_dir or os.path.join(os.environ.get("R", "."), "export", a.name)
    os.makedirs(out_dir, exist_ok=True)
    src = os.path.join(out_dir, os.path.basename(a.weights))
    shutil.copy(a.weights, src)
    base = YOLO(src)
    task = base.task
    vkw = dict(data=a.data, split=a.split, imgsz=a.imgsz, device=0, classes=a.classes, plots=False, batch=1,
               project=out_dir, name="val", exist_ok=True, verbose=False)
    rep = {"weights": a.weights, "task": task, "data": a.data, "split": a.split, "imgsz": a.imgsz,
           "note": "batch=1 latency on H200; edge-device numbers must be measured on the device", "formats": {}}

    t = time.time()
    rep["formats"]["pytorch_fp16"] = metrics(base.val(half=True, **vkw), task)
    jobs = [("onnx_fp32", dict(format="onnx", dynamic=False, simplify=True)),
            ("tensorrt_fp16", dict(format="engine", half=True)),
            ("tensorrt_int8", dict(format="engine", int8=True, data=a.data, fraction=0.25))]
    for name, kw in jobs:
        try:
            path = base.export(imgsz=a.imgsz, device=0, **kw)
            dst = os.path.join(out_dir, f"{a.name}_{name}{os.path.splitext(path)[1]}")
            shutil.move(path, dst)
            r = metrics(YOLO(dst, task=task).val(**vkw), task)
            r["file"] = dst
            r["size_mb"] = round(os.path.getsize(dst) / 2**20, 2)
            rep["formats"][name] = r
        except Exception as e:  # noqa: BLE001 — record the failure, keep going
            rep["formats"][name] = {"error": repr(e)[:400]}
        print(name, rep["formats"][name], flush=True)
    rep["formats"]["pytorch_fp16"]["size_mb"] = round(os.path.getsize(src) / 2**20, 2)
    rep["total_min"] = round((time.time() - t) / 60, 1)
    os.makedirs("evaluation/reports", exist_ok=True)
    json.dump(rep, open(f"evaluation/reports/quantization_{a.name}.json", "w"), indent=2)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
