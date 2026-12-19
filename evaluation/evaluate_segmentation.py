"""Path segmentation evaluation in the common schema (spec §14.2).

Works for any SegFormer checkpoint through inference.segmenter.PathSegmenter (pretrained
models are mapped by class name, fine-tuned ones predict the common schema directly), so the
baseline and the fine-tuned model are scored on identical images and labels.

Reports per-class IoU (classes present in GT), binary walkable IoU / recall / precision /
false-walkable rate, the same binary metrics with GT-alley pixels ignored (fair to models that
have no 'alley' concept), and corridor-level path status agreement.

    python evaluation/evaluate_segmentation.py --model <hf_id_or_dir> --root <aihub surface dir> --split test
"""
import argparse
import glob
import json
import os
import random
import sys
import time

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference.label_mapping import CID, COMMON, IGNORE, WALKABLE_IDS, build_lut  # noqa: E402
from inference.segmenter import PathSegmenter  # noqa: E402
from navigation.path_alignment import PathAligner  # noqa: E402


def binary(tp, fp, fn):
    return {"iou": round(tp / max(1, tp + fp + fn), 4), "recall": round(tp / max(1, tp + fn), 4),
            "precision": round(tp / max(1, tp + fp), 4), "false_walkable_rate": round(fp / max(1, tp + fp), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--input-h", type=int, default=544)
    ap.add_argument("--input-w", type=int, default=960)
    ap.add_argument("--kind", default="aihub_surface", help="aihub_surface | mapillary | ade20k | cityscapes | folder")
    ap.add_argument("--remap", default="", help="e.g. wall:other,obstacle:other (same as training)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from training.train_segmentation import list_source
    remap = dict(kv.split(":") for kv in a.remap.split(",") if kv)
    pairs, lut = list_source({"kind": a.kind, "root": a.root, "split": a.split, "remap": remap})
    lab_of = dict(pairs)
    imgs = sorted(lab_of)
    if a.limit:
        random.Random(0).shuffle(imgs)
        imgs = sorted(imgs[:a.limit])
    seg = PathSegmenter(a.model, input_size=(a.input_h, a.input_w))
    n = len(COMMON)
    conf = np.zeros((n, n), np.int64)
    wb = np.zeros(3, np.int64)       # tp, fp, fn walkable
    wb_na = np.zeros(3, np.int64)    # same, GT alley ignored
    walk = np.isin(np.arange(n), WALKABLE_IDS)
    agree, total_status, lat = 0, 0, []
    al_p, al_g = PathAligner(), PathAligner()
    for ip in imgs:
        flag = cv2.IMREAD_REDUCED_COLOR_2 if a.kind == "aihub_surface" else cv2.IMREAD_COLOR
        rgb = cv2.cvtColor(cv2.imread(ip, flag), cv2.COLOR_BGR2RGB)
        raw = np.array(Image.open(lab_of[ip]))
        gt = lut[(raw[..., 0] if raw.ndim == 3 else raw).astype(np.int64)]
        gt = cv2.resize(gt, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        t = time.perf_counter()
        out = seg(rgb)
        lat.append((time.perf_counter() - t) * 1000)
        pred = out["classes"].astype(np.int64)
        m = gt != IGNORE
        conf += np.bincount(gt[m] * n + pred[m], minlength=n * n).reshape(n, n)
        gw, pw = walk[np.where(m, gt, 0)] & m, walk[pred] & m
        wb += [np.sum(gw & pw), np.sum(~gw & pw), np.sum(gw & ~pw)]
        na = m & (gt != CID["alley"])
        wb_na += [np.sum(gw & pw & na), np.sum(~gw & pw & na), np.sum(gw & ~pw & na)]
        # corridor status agreement (independent frames → reset EMA each time)
        al_p.reset(), al_g.reset()
        sp, sg = al_p(out["walkable"]).status, al_g(gw).status
        total_status += 1
        agree += sp == sg
    iou = np.diag(conf) / np.maximum(1, conf.sum(0) + conf.sum(1) - np.diag(conf))
    present = conf.sum(1) > 0
    rep = {"model": a.model, "data": a.root, "split": a.split, "n_images": len(imgs),
           "kind": a.kind, "remap": remap, "input": [a.input_h, a.input_w],
           "miou_present_classes": round(float(iou[present].mean()), 4),
           "per_class_iou": {COMMON[i]: round(float(iou[i]), 4) for i in range(n) if present[i]},
           "gt_pixel_frac": {COMMON[i]: round(float(conf.sum(1)[i] / conf.sum()), 4) for i in range(n) if present[i]},
           "walkable": binary(*wb), "walkable_ignoring_gt_alley": binary(*wb_na),
           "path_status_agreement_with_gt_corridor": round(agree / max(1, total_status), 4),
           "latency_ms_p50": round(float(np.median(lat)), 1)}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rep, open(a.out, "w"), indent=2)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
