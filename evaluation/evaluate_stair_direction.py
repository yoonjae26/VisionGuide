"""Stage 3–4 evaluation: stair UP/DOWN/UNKNOWN from edges + metric depth + gravity (spec §4.4, §14.3).

Data: RGB-D stair dataset test split (154 RealSense D435i frames, 640×480).
- depth:    Depth_N.png is 8-bit; metres = png / 255 * max_mm / 1000, where
            Extrinsics_N.txt = "min_mm max_mm ax ay az" (min is 0 in all files we checked).
            Verified against the point cloud (median depth within ~0.15 m; cloud clipped at 3 m).
- gravity:  (ax, ay, az) is the accelerometer (|a| ≈ 9.4–9.6 m/s²) in the camera frame
            (x right, y down, z forward); gravity direction = -a/|a|.
- K:        not shipped; estimated from the point clouds' angular extent: fx≈612, fy≈612, cx≈322, cy≈234.
Labels:     data/annotations/rgbd_stair_test_direction_labels.json (manual, single annotator).

    python evaluation/evaluate_stair_direction.py --weights <stair_pose.pt> --root "<.../test>" [--mono]
"""
import argparse
import json
import os
import re
import sys
from collections import Counter

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference.stair_detector import StairConfig, StairDetector  # noqa: E402

K = np.array([[612.3, 0, 322.1], [0, 611.6, 233.9], [0, 0, 1]], dtype=np.float32)


def macro_f1(y, p, classes):
    f1s = []
    for c in classes:
        tp = sum(a == c and b == c for a, b in zip(y, p))
        fp = sum(a != c and b == c for a, b in zip(y, p))
        fn = sum(a == c and b != c for a, b in zip(y, p))
        f1s.append(0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--root", required=True, help="RGB-D stair dataset test folder")
    ap.add_argument("--labels", default="data/annotations/rgbd_stair_test_direction_labels.json")
    ap.add_argument("--mono", action="store_true", help="use Depth-Anything-V2 metric instead of sensor depth")
    ap.add_argument("--no-gravity", action="store_true", help="ablation: assume level camera")
    ap.add_argument("--slope", type=float, default=0.25)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    labels = json.load(open(a.labels))["labels"]
    det = StairDetector(a.weights, cfg=StairConfig(dir_slope_thresh=a.slope))
    mono = None
    if a.mono:
        from inference.depth_estimator import MetricDepthEstimator
        mono = MetricDepthEstimator()

    rows = []
    for name in sorted(labels, key=lambda s: int(re.findall(r"\d+", s)[0])):
        i = re.findall(r"\d+", name)[0]
        bgr = cv2.imread(os.path.join(a.root, "images", f"color_{i}.png"))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        ext = list(map(float, open(os.path.join(a.root, "extrinsicses", f"Extrinsics_{i}.txt")).read().split()))
        if mono:
            d = mono(rgb)
            depth, valid = d["depth"], d["valid"]
        else:
            png = cv2.imread(os.path.join(a.root, "depthes", f"Depth_{i}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32)
            depth = (png / 255.0 * (ext[1] - ext[0]) + ext[0]) / 1000.0
            valid = png > 0
        acc = np.array(ext[2:5], dtype=np.float32)
        grav = np.array([0, 1, 0], np.float32) if a.no_gravity else -acc / np.linalg.norm(acc)
        edges = det.detect_edges(rgb)
        det.lift_edges(edges, depth, valid, K, grav)
        d_geo, conf, ev = det.direction_from_geometry(edges)
        cue, _ = det.direction_cue_convex_concave(edges)
        pred = d_geo if conf >= 0.5 else "UNKNOWN"
        if pred != "UNKNOWN" and cue != "UNKNOWN" and cue != pred and conf * 0.5 < 0.5:
            pred = "UNKNOWN"  # same disagreement rule as runtime
        riser = det.riser_height(edges)
        pitch = float(np.degrees(np.arcsin(np.clip(grav[2], -1, 1))))  # + = camera pitched down
        rows.append({"name": name, "label": labels[name], "pred": pred, "geo": d_geo, "conf": round(conf, 3),
                     "cue": cue, "n_edges": len(edges), "n3d": ev.get("n3d"), "slope": ev.get("slope"),
                     "r2": ev.get("r2"), "riser_m": None if riser is None else round(riser, 3),
                     "camera_pitch_down_deg": round(pitch, 1),
                     "first_edge_m": round(min([e.depth_m for e in edges if e.depth_m] or [np.nan]), 2)})

    lab = [r for r in rows if r["label"] in ("UP", "DOWN")]
    decided = [r for r in lab if r["pred"] != "UNKNOWN"]
    correct = sum(r["pred"] == r["label"] for r in decided)
    cue_dec = [r for r in lab if r["cue"] != "UNKNOWN"]
    y_all = [r["label"] if r["label"] != "UNCLEAR" else "UNKNOWN" for r in rows]
    p_all = [r["pred"] for r in rows]
    risers = [r["riser_m"] for r in rows if r["riser_m"]]
    rep = {
        "weights": a.weights, "depth_source": "depth_anything_v2_metric_indoor_small" if a.mono else "realsense_sensor",
        "gravity": "none (level-camera ablation)" if a.no_gravity else "accelerometer",
        "slope_threshold": a.slope, "n_images": len(rows), "label_counts": dict(Counter(r["label"] for r in rows)),
        "on_UP_DOWN_labels": {
            "n": len(lab), "coverage_decided": round(len(decided) / max(1, len(lab)), 4),
            "accuracy_when_decided": round(correct / max(1, len(decided)), 4),
            "wrong_direction_rate_over_all_labeled": round((len(decided) - correct) / max(1, len(lab)), 4),
            "confusion": dict(Counter(f"{r['label']}->{r['pred']}" for r in lab)),
            "convex_concave_cue_alone": {
                "coverage": round(len(cue_dec) / max(1, len(lab)), 4),
                "accuracy_when_decided": round(sum(r["cue"] == r["label"] for r in cue_dec) / max(1, len(cue_dec)), 4)}},
        "on_UNCLEAR_labels": dict(Counter(r["pred"] for r in rows if r["label"] == "UNCLEAR")),
        "macro_f1_up_down_unknown": round(macro_f1(y_all, p_all, ["UP", "DOWN", "UNKNOWN"]), 4),
        "riser_height_estimates_m": {"n": len(risers), "median": round(float(np.median(risers)), 3) if risers else None,
                                     "p10": round(float(np.percentile(risers, 10)), 3) if risers else None,
                                     "p90": round(float(np.percentile(risers, 90)), 3) if risers else None,
                                     "note": "no ground-truth riser height in this dataset"},
        "rows": rows,
    }
    tag = ("mono" if a.mono else "sensor") + ("_nograv" if a.no_gravity else "")
    out = a.out or f"evaluation/reports/stair_direction_{tag}.json"
    json.dump(rep, open(out, "w"), indent=2)
    print(json.dumps({k: v for k, v in rep.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
