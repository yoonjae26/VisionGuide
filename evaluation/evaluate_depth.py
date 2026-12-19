"""Metric depth evaluation on NYU Depth V2 official test split (654 images) — spec §8.1-D, §14.4.

Metrics on the Eigen crop, depth range (1e-3, 10] m, NO scale alignment (metric claim):
AbsRel, SqRel, RMSE, RMSE-log, log10, δ1/δ2/δ3. Median-scaled AbsRel is reported only as a
diagnostic of shape-vs-scale error, never as the headline number.

    python evaluation/evaluate_depth.py --mat data/raw/nyu_depth/nyu_depth_v2_labeled.mat \
        --splits data/raw/nyu_depth/splits.mat --model depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf
"""
import argparse
import json
import os
import sys
import time

import h5py
import numpy as np
import scipy.io

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference.depth_estimator import MetricDepthEstimator  # noqa: E402

EIGEN = (slice(45, 471), slice(41, 601))


def metrics(pred, gt):
    m = (gt > 1e-3) & (gt <= 10)
    crop = np.zeros_like(m)
    crop[EIGEN] = True
    m &= crop
    p, g = np.clip(pred[m], 1e-3, 10), gt[m]
    thr = np.maximum(p / g, g / p)
    out = {
        "abs_rel": np.mean(np.abs(p - g) / g), "sq_rel": np.mean((p - g) ** 2 / g),
        "rmse": np.sqrt(np.mean((p - g) ** 2)), "rmse_log": np.sqrt(np.mean((np.log(p) - np.log(g)) ** 2)),
        "log10": np.mean(np.abs(np.log10(p) - np.log10(g))),
        "d1": np.mean(thr < 1.25), "d2": np.mean(thr < 1.25 ** 2), "d3": np.mean(thr < 1.25 ** 3),
    }
    s = np.median(g) / np.median(p)
    out["abs_rel_median_scaled"] = np.mean(np.abs(p * s - g) / g)
    out["scale_ratio_gt_over_pred"] = s
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mat", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--model", default="depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf")
    ap.add_argument("--input-size", type=int, default=0, help="0 = keep aspect ratio (processor default)")
    ap.add_argument("--fp16", type=int, default=1)
    ap.add_argument("--out", default="evaluation/reports/depth_nyu_test.json")
    a = ap.parse_args()

    test_idx = scipy.io.loadmat(a.splits)["testNdxs"].ravel() - 1
    est = MetricDepthEstimator(a.model, fp16=bool(a.fp16), input_size=a.input_size or None)
    f = h5py.File(a.mat, "r")
    imgs, deps = f["images"], f["depths"]
    acc, lat = [], []
    for k, i in enumerate(test_idx):
        rgb = np.ascontiguousarray(imgs[i].transpose(2, 1, 0))  # (3,W,H) → (H,W,3)
        gt = deps[i].T.astype(np.float32)
        t = time.perf_counter()
        pred = est(rgb)["depth"]
        lat.append((time.perf_counter() - t) * 1000)
        acc.append(metrics(pred, gt))
        if k % 100 == 0:
            print(k, {kk: round(float(v), 4) for kk, v in acc[-1].items()}, flush=True)
    res = {kk: round(float(np.mean([x[kk] for x in acc])), 4) for kk in acc[0]}
    rep = {"model": a.model, "dataset": "NYU Depth V2 labeled, official test split", "n": len(acc),
           "crop": "Eigen (45:471, 41:601)", "depth_range_m": [0.001, 10], "scale_alignment": "none (metric)",
           "input_size": a.input_size or "processor default (aspect kept)", "fp16": bool(a.fp16), "metrics": res,
           "latency_ms_mean": round(float(np.mean(lat[5:])), 1)}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rep, open(a.out, "w"), indent=2)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
