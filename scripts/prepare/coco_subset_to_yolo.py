"""COCO 2017 → YOLO detection subset with walking-safety classes (spec §3.2-A, §4.3).

Images with none of the selected classes are kept as negatives at --neg-frac.
COCO val2017 is the validation set; a test split is NOT carved from COCO (campus test
data is the real test, spec §8.2).

    python -I coco_subset_to_yolo.py <coco_root> <out_dir> [--neg-frac 0.1]
"""
import argparse
import json
import os
import random
from collections import Counter, defaultdict

# order defines our class ids
CLASSES = [
    ("person", "person"), ("bicycle", "bicycle"), ("motorcycle", "motorcycle"), ("car", "car"),
    ("bus", "bus"), ("truck", "truck"), ("chair", "chair"), ("bench", "bench"),
    ("dining table", "table"), ("backpack", "backpack"), ("handbag", "handbag"),
    ("suitcase", "suitcase"), ("potted plant", "potted plant"), ("traffic light", "traffic light"),
    ("stop sign", "stop sign"), ("fire hydrant", "fire hydrant"),
]


def convert(ann_file, img_dir, out, split, neg_frac, rng):
    d = json.load(open(ann_file))
    name2cat = {c["name"]: c["id"] for c in d["categories"]}
    cat2ours = {name2cat[src]: i for i, (src, _) in enumerate(CLASSES)}
    imgs = {im["id"]: im for im in d["images"]}
    per_img = defaultdict(list)
    for a in d["annotations"]:
        if a["category_id"] in cat2ours and not a.get("iscrowd", 0):
            per_img[a["image_id"]].append(a)
    os.makedirs(os.path.join(out, "images", split), exist_ok=True)
    os.makedirs(os.path.join(out, "labels", split), exist_ok=True)
    cnt, n_pos, n_neg = Counter(), 0, 0
    for iid, im in imgs.items():
        anns = per_img.get(iid, [])
        if not anns and rng.random() > neg_frac:
            continue
        W, H = im["width"], im["height"]
        lines = []
        for a in anns:
            x, y, w, h = a["bbox"]
            if w < 1 or h < 1:
                continue
            c = cat2ours[a["category_id"]]
            cnt[CLASSES[c][1]] += 1
            lines.append(f"{c} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}")
        src = os.path.abspath(os.path.join(img_dir, im["file_name"]))
        dst = os.path.join(out, "images", split, im["file_name"])
        if not os.path.exists(dst):
            os.symlink(src, dst)
        with open(os.path.join(out, "labels", split, im["file_name"].rsplit(".", 1)[0] + ".txt"), "w") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
        n_pos += bool(lines)
        n_neg += not lines
    return {"images_with_objects": n_pos, "negative_images": n_neg, "instances": dict(cnt)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("coco")
    ap.add_argument("out")
    ap.add_argument("--neg-frac", type=float, default=0.1)
    a = ap.parse_args()
    rng = random.Random(0)
    rep = {}
    for split in ("train", "val"):
        rep[split] = convert(os.path.join(a.coco, "annotations", f"instances_{split}2017.json"),
                             os.path.join(a.coco, f"{split}2017"), a.out, split, a.neg_frac, rng)
    with open(os.path.join(a.out, "data.yaml"), "w") as f:
        f.write(f"path: {os.path.abspath(a.out)}\ntrain: images/train\nval: images/val\nnames:\n")
        for i, (_, n) in enumerate(CLASSES):
            f.write(f"  {i}: {n}\n")
    rep["classes"] = [n for _, n in CLASSES]
    json.dump(rep, open(os.path.join(a.out, "prepare_report.json"), "w"), indent=2)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
