"""Indoor walkable check on NYU Depth V2 labeled test split (654 images).

GT walkable = NYU pixel classes floor / floor mat / rug / carpet. Measures whether a path
segmenter still recognises indoor floors (e.g. after fine-tuning on outdoor-only data).

    python evaluation/evaluate_seg_indoor_nyu.py --model <hf_id_or_dir> --out <json>
"""
import argparse
import json
import os
import sys

import h5py
import numpy as np
import scipy.io

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference.segmenter import PathSegmenter  # noqa: E402

FLOOR_NAMES = {"floor", "floor mat", "rug", "carpet"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mat", default=os.path.join(os.environ.get("R", "."), "data/raw/nyu_depth/nyu_depth_v2_labeled.mat"))
    ap.add_argument("--splits", default=os.path.join(os.environ.get("R", "."), "data/raw/nyu_depth/splits.mat"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    f = h5py.File(a.mat, "r")
    names = ["".join(chr(c) for c in f[f["names"][0, i]][:, 0]) for i in range(f["names"].shape[1])]
    floor_ids = [i + 1 for i, n in enumerate(names) if n in FLOOR_NAMES]  # labels are 1-based, 0 = unlabeled
    idx = scipy.io.loadmat(a.splits)["testNdxs"].ravel() - 1
    seg = PathSegmenter(a.model, input_size=(480, 640))
    tp = fp = fn = 0
    for i in idx:
        rgb = np.ascontiguousarray(f["images"][i].transpose(2, 1, 0))
        lab = f["labels"][i].T
        valid = lab > 0
        gt = np.isin(lab, floor_ids) & valid
        pr = seg(rgb)["walkable"] & valid
        tp += np.sum(gt & pr)
        fp += np.sum(~gt & pr)
        fn += np.sum(gt & ~pr)
    rep = {"model": a.model, "dataset": "NYU Depth V2 labeled test (654)", "gt_walkable": sorted(FLOOR_NAMES),
           "floor_iou": round(tp / max(1, tp + fp + fn), 4), "floor_recall": round(tp / max(1, tp + fn), 4),
           "precision": round(tp / max(1, tp + fp), 4), "false_walkable_rate": round(fp / max(1, tp + fp), 4)}
    json.dump(rep, open(a.out, "w"), indent=2)
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
