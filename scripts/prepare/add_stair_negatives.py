"""Build stair_lines_yolo_v3 = v2 + negative (no-stairs) images in the TRAIN split only.

Why: every image of the Mendeley stair dataset contains stairs, so the edge detector never
saw stair-free scenes and fires on railings, shelves, tiles (24.6 % single-frame false-alarm
rate at ≥2 edges on COCO val). Negatives come from COCO train2017 whose captions do not
mention stairs/steps/escalators; evaluation negatives stay on COCO val2017 (disjoint).

    python -I add_stair_negatives.py <v2_dir> <v3_dir> <coco_root> [--n 3000]
"""
import argparse
import json
import os
import random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("v2")
    ap.add_argument("v3")
    ap.add_argument("coco")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    for sp in ("train", "val", "test"):
        for kind in ("images", "labels"):
            d = os.path.join(a.v3, kind, sp)
            os.makedirs(d, exist_ok=True)
            src = os.path.join(a.v2, kind, sp)
            for f in os.listdir(src):
                dst = os.path.join(d, f)
                if not os.path.exists(dst):
                    s = os.path.join(src, f)
                    os.symlink(os.path.realpath(s), dst)

    cap = json.load(open(os.path.join(a.coco, "annotations", "captions_train2017.json")))
    bad = {c["image_id"] for c in cap["annotations"]
           if any(w in c["caption"].lower() for w in ("stair", "step", "escalator", "ladder"))}
    ids = sorted({im["id"] for im in cap["images"]} - bad)
    rng.shuffle(ids)
    files = {im["id"]: im["file_name"] for im in cap["images"]}
    added = 0
    for iid in ids[:a.n]:
        src = os.path.join(a.coco, "train2017", files[iid])
        if not os.path.exists(src):
            continue
        name = "neg_coco_" + files[iid]
        os.symlink(os.path.abspath(src), os.path.join(a.v3, "images", "train", name))
        open(os.path.join(a.v3, "labels", "train", name.rsplit(".", 1)[0] + ".txt"), "w").close()
        added += 1
    with open(os.path.join(a.v3, "data.yaml"), "w") as f:
        f.write(f"path: {os.path.abspath(a.v3)}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                "kpt_shape: [2, 3]\nflip_idx: [1, 0]\nnames:\n  0: convex\n  1: concave\n")
    rep = {"base": a.v2, "negatives_added_to_train": added, "source": "COCO train2017, caption-filtered",
           "excluded_caption_words": ["stair", "step", "escalator", "ladder"], "seed": a.seed}
    json.dump(rep, open(os.path.join(a.v3, "negatives_report.json"), "w"), indent=2)
    print(rep)


if __name__ == "__main__":
    main()
