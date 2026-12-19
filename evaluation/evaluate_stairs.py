"""Stair evaluation (spec §14.3).

1. Edge localization on the held-out stair test split: match predicted to GT edges
   (Hungarian on mean endpoint distance) → endpoint error (px @512), edge recall/precision.
2. Single-frame presence: positives = stair test images; negatives = a folder of images
   without stairs (e.g. NYU test or COCO val filtered by caller) → recall, false-alarm rate,
   at several thresholds on the number of confident edges.

    python evaluation/evaluate_stairs.py --weights runs/stair/.../best.pt \
        --data data/processed/stair_lines_yolo_v2 --negatives <dir> [--neg-limit 1000]
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def load_gt(path, W, H):
    out = []
    if os.path.exists(path):
        for l in open(path):
            p = l.split()
            if len(p) >= 11:
                out.append((int(p[0]), np.array([[float(p[5]) * W, float(p[6]) * H], [float(p[8]) * W, float(p[9]) * H]])))
    return out


def line_dist(a, b):
    d1 = np.linalg.norm(a - b, axis=1).mean()
    d2 = np.linalg.norm(a - b[::-1], axis=1).mean()
    return min(d1, d2)


def _pt_seg(p, a, b):
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-9), 0, 1)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)


def chamfer(g, p, n=16):
    """Symmetric mean point-to-segment distance: line position error, insensitive to where
    exactly an annotator / the model put the endpoints along the same edge."""
    t = np.linspace(0, 1, n)[:, None]
    sg, sp = g[0] + t * (g[1] - g[0]), p[0] + t * (p[1] - p[0])
    return 0.5 * (_pt_seg(sg, p[0], p[1]).mean() + _pt_seg(sp, g[0], g[1]).mean())


def predict(model, img, conf, imgsz):
    r = model.predict(img, imgsz=imgsz, conf=conf, device=0, verbose=False)[0]
    if r.keypoints is None or r.boxes is None or len(r.boxes) == 0:
        return []
    kp = r.keypoints.xy.cpu().numpy()
    return list(zip(r.boxes.cls.cpu().numpy().astype(int), kp, r.boxes.conf.cpu().numpy()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--negatives", default=None)
    ap.add_argument("--neg-limit", type=int, default=1000)
    ap.add_argument("--coco-captions", default=None, help="captions_val2017.json to filter negatives")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--match-px", type=float, default=20.0)
    ap.add_argument("--out", default="evaluation/reports/stair_eval.json")
    a = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(a.weights)

    imgs = sorted(glob.glob(os.path.join(a.data, "images", a.split, "*")))
    errs, tp, n_gt, n_pred, cls_ok, pos_counts = [], 0, 0, 0, 0, []
    ch_errs, ch_tp = [], 0
    for ip in imgs:
        img = cv2.imread(ip)
        H, W = img.shape[:2]
        gt = load_gt(ip.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt", W, H)
        pr = predict(model, img, a.conf, a.imgsz)
        pos_counts.append(len(pr))
        n_gt += len(gt)
        n_pred += len(pr)
        if gt and pr:
            D = np.array([[line_dist(g[1], p[1]) for p in pr] for g in gt])
            r, c = linear_sum_assignment(D)
            for i, j in zip(r, c):
                if D[i, j] <= a.match_px:
                    tp += 1
                    errs.append(D[i, j])
                    cls_ok += int(gt[i][0] == pr[j][0])
            C = np.array([[chamfer(g[1], p[1]) for p in pr] for g in gt])
            r, c = linear_sum_assignment(C)
            for i, j in zip(r, c):
                if C[i, j] <= a.match_px / 2:
                    ch_tp += 1
                    ch_errs.append(C[i, j])
    rep = {"weights": a.weights, "split": a.split, "images": len(imgs), "conf": a.conf,
           "edge_match_threshold_px": a.match_px,
           "edge_recall": round(tp / max(1, n_gt), 4), "edge_precision": round(tp / max(1, n_pred), 4),
           "endpoint_error_px_mean": round(float(np.mean(errs)), 2) if errs else None,
           "endpoint_error_px_median": round(float(np.median(errs)), 2) if errs else None,
           "chamfer_match_threshold_px": a.match_px / 2,
           "edge_recall_chamfer": round(ch_tp / max(1, n_gt), 4),
           "edge_precision_chamfer": round(ch_tp / max(1, n_pred), 4),
           "chamfer_px_median": round(float(np.median(ch_errs)), 2) if ch_errs else None,
           "convex_concave_accuracy_on_matched": round(cls_ok / max(1, tp), 4)}

    if a.negatives:
        negs = sorted(f for e in ("jpg", "jpeg", "png") for f in glob.glob(os.path.join(a.negatives, f"*.{e}")))
        if a.coco_captions:  # drop COCO images whose captions mention stairs/steps
            cap = json.load(open(a.coco_captions))
            bad = {c["image_id"] for c in cap["annotations"]
                   if any(w in c["caption"].lower() for w in ("stair", "step", "escalator"))}
            negs = [f for f in negs if int(os.path.splitext(os.path.basename(f))[0]) not in bad]
        negs = negs[:a.neg_limit]
        neg_counts = [len(predict(model, cv2.imread(f), a.conf, a.imgsz)) for f in negs]
        pres = {}
        for k in (1, 2, 3):
            pres[f"min_edges_{k}"] = {
                "recall": round(float(np.mean(np.array(pos_counts) >= k)), 4),
                "false_alarm_rate": round(float(np.mean(np.array(neg_counts) >= k)), 4)}
        rep["presence_single_frame"] = pres
        rep["negatives"] = {"dir": a.negatives, "n": len(negs),
                            "note": "negatives may contain a few real stairs; false alarms are an upper bound"}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rep, open(a.out, "w"), indent=2)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
