"""Convert 'Stair dataset with depth maps' line labels to a YOLO-pose dataset.

Source label line: `cls x1 y1 x2 y2` (pixel endpoints of one stair edge; cls 0 convex, 1 concave).
YOLO-pose line:    `cls cx cy w h  kx1 ky1 2  kx2 ky2 2` (normalised), kpt_shape [2,3].

Leakage control (spec §8.2): variants of the same capture (`color_17`, `color_17_l`,
`color_17_r`, `color_17_night`, ...) share a *group id*. The original val split is kept
as val only if no group crosses train/val; otherwise groups are re-split. A held-out
test split is carved from train by group.

Usage: python -I stair_lines_to_yolo.py <src_root_with_train_val> <out_dir> [--test-frac 0.1]
"""
import argparse
import json
import os
import random
import re
from collections import defaultdict

from PIL import Image

IMG_EXT = (".jpg", ".jpeg", ".png")


def group_id(stem: str) -> str:
    # capture variants (_l, _r, _night, ...) share the prefix+number: color_17, park17, sh_17
    m = re.match(r"(color_|park|sh_)(\d+)", stem)
    return f"{m.group(1)}{m.group(2)}" if m else stem


def find_split(src, split):
    d = os.path.join(src, split)
    imgs = {os.path.splitext(f)[0]: os.path.join(d, "images", f)
            for f in os.listdir(os.path.join(d, "images")) if f.lower().endswith(IMG_EXT)}
    labs = {os.path.splitext(f)[0]: os.path.join(d, "labels", f)
            for f in os.listdir(os.path.join(d, "labels")) if f.endswith(".txt")}
    deps = {}
    if os.path.isdir(os.path.join(d, "depthes")):
        deps = {os.path.splitext(f)[0]: os.path.join(d, "depthes", f) for f in os.listdir(os.path.join(d, "depthes"))}
    return {k: (imgs[k], labs.get(k), deps.get(k)) for k in imgs}


def convert(lbl_path, W, H, pad=6):
    out, n_bad = [], 0
    if not lbl_path or not os.path.exists(lbl_path):
        return out, n_bad
    for line in open(lbl_path):
        p = line.split()
        if len(p) != 5:
            n_bad += 1
            continue
        c, x1, y1, x2, y2 = int(float(p[0])), *map(float, p[1:])
        if x1 > x2:  # canonical order: left endpoint first (flip_idx [1,0] then works)
            x1, y1, x2, y2 = x2, y2, x1, y1
        x1, x2 = min(max(x1, 0), W - 1), min(max(x2, 0), W - 1)
        y1, y2 = min(max(y1, 0), H - 1), min(max(y2, 0), H - 1)
        bx1, bx2 = max(0, min(x1, x2) - pad), min(W, max(x1, x2) + pad)
        by1, by2 = max(0, min(y1, y2) - pad), min(H, max(y1, y2) + pad)
        if bx2 - bx1 < 4:
            n_bad += 1
            continue
        cx, cy, bw, bh = (bx1 + bx2) / 2 / W, (by1 + by2) / 2 / H, (bx2 - bx1) / W, (by2 - by1) / H
        out.append(f"{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} {x1 / W:.6f} {y1 / H:.6f} 2 {x2 / W:.6f} {y2 / H:.6f} 2")
    return out, n_bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--test-frac", type=float, default=0.125)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed)

    tr, va = find_split(a.src, "train"), find_split(a.src, "val")
    g_tr = {group_id(k) for k in tr}
    g_va = {group_id(k) for k in va}
    overlap = g_tr & g_va
    report = {"train_items": len(tr), "val_items": len(va), "train_groups": len(g_tr),
              "val_groups": len(g_va), "group_overlap_train_val": len(overlap)}

    allitems = {**{("train", k): v for k, v in tr.items()}, **{("val", k): v for k, v in va.items()}}
    groups = defaultdict(list)
    for (s, k), v in allitems.items():
        groups[group_id(k)].append(((s, k), v))

    # The original split leaks (variants of one capture in both train and val), so all
    # groups are pooled and re-split by group: val/test = test_frac each, rest train.
    all_groups = sorted(groups)
    random.shuffle(all_groups)
    n = max(1, int(len(all_groups) * a.test_frac))
    val_groups, test_groups = set(all_groups[:n]), set(all_groups[n:2 * n])
    split_of = {g: ("val" if g in val_groups else "test" if g in test_groups else "train") for g in groups}

    stats = defaultdict(lambda: defaultdict(int))
    split_lists = defaultdict(list)
    for g, items in groups.items():
        sp = split_of[g]
        for (_, k), (img, lbl, dep) in items:
            uid = f"{_}_{k}"
            with Image.open(img) as im:
                W, H = im.size
            lines, bad = convert(lbl, W, H)
            os.makedirs(os.path.join(a.out, "images", sp), exist_ok=True)
            os.makedirs(os.path.join(a.out, "labels", sp), exist_ok=True)
            dst = os.path.join(a.out, "images", sp, uid + os.path.splitext(img)[1])
            if not os.path.exists(dst):
                os.symlink(os.path.abspath(img), dst)
            with open(os.path.join(a.out, "labels", sp, uid + ".txt"), "w") as f:
                f.write("\n".join(lines) + ("\n" if lines else ""))
            split_lists[sp].append({"uid": uid, "image": img, "depth": dep, "group": g, "W": W, "H": H})
            s = stats[sp]
            s["images"] += 1
            s["lines"] += len(lines)
            s["convex"] += sum(l.startswith("0 ") for l in lines)
            s["concave"] += sum(l.startswith("1 ") for l in lines)
            s["bad_lines"] += bad
            s["empty"] += int(not lines)
            s[f"size_{W}x{H}"] += 1

    os.makedirs(os.path.join(a.out, "splits"), exist_ok=True)
    for sp, lst in split_lists.items():
        json.dump(lst, open(os.path.join(a.out, "splits", f"{sp}.json"), "w"))
    with open(os.path.join(a.out, "data.yaml"), "w") as f:
        f.write(f"path: {os.path.abspath(a.out)}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                "kpt_shape: [2, 3]\nflip_idx: [1, 0]\nnames:\n  0: convex\n  1: concave\n")
    report["splits"] = {k: dict(v) for k, v in stats.items()}
    report["split_policy"] = "original split leaks across variants -> pooled and re-split by capture group (color_N|parkN|sh_N): train 75%, val 12.5%, test 12.5% of groups"
    json.dump(report, open(os.path.join(a.out, "prepare_report.json"), "w"), indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
