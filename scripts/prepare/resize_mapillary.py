"""Make a training copy of Mapillary Vistas v2.0 with the long side reduced to --max-side.

Only {training,validation}/images and v2.0/labels are written (instances / panoptic / polygons
are not needed for semantic segmentation). Images: INTER_AREA, JPEG q92. Labels: nearest,
saved as 8-bit palette-index PNG (indices unchanged). The source folder is only read.

    python resize_mapillary.py "E:/archive/Mapillary Vistas" <out_dir> [--max-side 1024] [--workers 14]
"""
import argparse
import os
import shutil
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image


def job(args):
    src_img, src_lab, dst_img, dst_lab, max_side = args
    if os.path.exists(dst_img) and os.path.exists(dst_lab):
        return "skip"
    im = Image.open(src_img).convert("RGB")
    lb = Image.open(src_lab)
    if lb.size != im.size:
        return f"size_mismatch {src_img}"
    s = max_side / max(im.size)
    if s < 1:
        size = (round(im.size[0] * s), round(im.size[1] * s))
        im = im.resize(size, Image.Resampling.BOX)
        lb = Image.fromarray(np.array(lb)).resize(size, Image.Resampling.NEAREST)
    else:
        lb = Image.fromarray(np.array(lb))
    im.save(dst_img, quality=92)
    lb.save(dst_lab)
    return "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    jobs = []
    for split in ("training", "validation"):
        di, dl = os.path.join(a.out, split, "images"), os.path.join(a.out, split, "v2.0", "labels")
        os.makedirs(di, exist_ok=True)
        os.makedirs(dl, exist_ok=True)
        for f in sorted(os.listdir(os.path.join(a.src, split, "images"))):
            stem = f.rsplit(".", 1)[0]
            jobs.append((os.path.join(a.src, split, "images", f), os.path.join(a.src, split, "v2.0", "labels", stem + ".png"),
                         os.path.join(di, stem + ".jpg"), os.path.join(dl, stem + ".png"), a.max_side))
    for f in ("config_v2.0.json", "README"):
        shutil.copy(os.path.join(a.src, f), os.path.join(a.out, f))
    stats = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for n, r in enumerate(ex.map(job, jobs, chunksize=32), 1):
            k = r.split()[0]
            stats[k] = stats.get(k, 0) + 1
            if k == "size_mismatch":
                print(r, flush=True)
            if n % 2000 == 0:
                print(n, "/", len(jobs), stats, flush=True)
    print("DONE", stats, flush=True)


if __name__ == "__main__":
    main()
