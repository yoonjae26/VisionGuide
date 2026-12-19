"""Path segmentation fine-tuning (spec §8.1-A): SegFormer-B0 → common 9-class schema.

Supported sources (labels mapped by class *name* via inference/label_mapping.py):
  cityscapes : leftImg8bit/{split}/*/*_leftImg8bit.png + gtFine/{split}/*/*_gtFine_labelIds.png
  mapillary  : {split}/images/*.jpg + {split}/v2.0/labels/*.png + config_v2.0.json
  folder     : images/{split}/* + labels/{split}/*.png + id2label.json   (e.g. campus_custom)
  aihub_surface : AIHub 인도보행 package — images/{split}/*.jpg + masks/{split}/*.png + classes.json
                  (pedestrian-view Korean sidewalks; split by folder upstream, read-only use)
  ade20k     : ADEChallengeData2016/images/{training,validation}/*.jpg + annotations/.../*.png
               (value v = ADE class v-1 in the SegFormer-ADE id2label; 0 = unlabeled → ignore)
Per-source option `remap: {wall: other, obstacle: other}` merges common classes so that sources
with different granularity (AIHub 'background' vs ADE walls/objects) do not contradict each other.

    CUDA_VISIBLE_DEVICES=0 python training/train_segmentation.py --config configs/segmentation.yaml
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
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference.label_mapping import COMMON, IGNORE, WALKABLE_IDS, build_lut  # noqa: E402

CITYSCAPES_LABELS = {  # full labelIds (cityscapesScripts labels.py); unlabeled-ish → ignore
    0: "unlabeled", 1: "ego vehicle", 2: "rectification border", 3: "out of roi", 4: "static", 5: "dynamic",
    6: "ground", 7: "road", 8: "sidewalk", 9: "parking", 10: "rail track", 11: "building", 12: "wall",
    13: "fence", 14: "guard rail", 15: "bridge", 16: "tunnel", 17: "pole", 18: "polegroup",
    19: "traffic light", 20: "traffic sign", 21: "vegetation", 22: "terrain", 23: "sky", 24: "person",
    25: "rider", 26: "car", 27: "truck", 28: "bus", 29: "caravan", 30: "trailer", 31: "train",
    32: "motorcycle", 33: "bicycle"}
CITYSCAPES_IGNORE = [0, 1, 2, 3, 4, 5, 6]  # 'ground' is ambiguous (could be sidewalk or terrain)


def list_source(src):
    kind, root, split = src["kind"], src["root"], src["split"]
    if kind == "cityscapes":
        imgs = sorted(glob.glob(f"{root}/leftImg8bit/{split}/*/*_leftImg8bit.png"))
        labs = [p.replace("leftImg8bit", "gtFine", 1).replace("_leftImg8bit.png", "_gtFine_labelIds.png")
                for p in imgs]
        lut = build_lut(CITYSCAPES_LABELS, unlabeled_ids=CITYSCAPES_IGNORE)
        lut[[15, 16, 29, 30]] = [COMMON.index("wall"), COMMON.index("wall"), COMMON.index("obstacle"),
                                 COMMON.index("obstacle")]
    elif kind == "mapillary":
        cfg = json.load(open(f"{root}/config_v2.0.json"))
        id2 = {i: l["name"] for i, l in enumerate(cfg["labels"])}
        imgs = sorted(glob.glob(f"{root}/{split}/images/*.jpg"))
        labs = [p.replace("/images/", "/v2.0/labels/").replace(".jpg", ".png") for p in imgs]
        unl = [i for i, n in id2.items() if n in ("void--unlabeled", "void--ego-vehicle", "void--car-mount")]
        lut = build_lut(id2, unlabeled_ids=unl)
    elif kind == "aihub_surface":
        cls = json.load(open(f"{root}/classes.json"))
        id2 = {c["id"]: c["name"] for c in cls["classes"]}
        imgs = sorted(glob.glob(f"{root}/images/{split}/*.jpg"))
        labs = [p.replace("/images/", "/masks/").rsplit(".", 1)[0] + ".png" for p in imgs]
        lut = build_lut(id2)
    elif kind == "ade20k":
        from transformers import AutoConfig
        id2 = AutoConfig.from_pretrained("nvidia/segformer-b0-finetuned-ade-512-512").id2label
        imgs = sorted(glob.glob(f"{root}/images/{split}/*.jpg"))
        labs = [p.replace("/images/", "/annotations/").rsplit(".", 1)[0] + ".png" for p in imgs]
        lut = build_lut({int(i) + 1: n for i, n in id2.items()}, unlabeled_ids=[0])
    elif kind == "folder":
        id2 = {int(k): v for k, v in json.load(open(f"{root}/id2label.json")).items()}
        imgs = sorted(glob.glob(f"{root}/images/{split}/*"))
        labs = [os.path.join(root, "labels", split, os.path.splitext(os.path.basename(p))[0] + ".png") for p in imgs]
        lut = build_lut(id2)
    else:
        raise ValueError(kind)
    for src_name, dst_name in (src.get("remap") or {}).items():
        lut[lut == COMMON.index(src_name)] = COMMON.index(dst_name)
    pairs = [(i, l) for i, l in zip(imgs, labs) if os.path.exists(l)]
    if src.get("max_items"):
        random.Random(0).shuffle(pairs)
        pairs = pairs[:src["max_items"]]
    return pairs, lut


class SegDataset(Dataset):
    MEAN = np.array([0.485, 0.456, 0.406], np.float32)
    STD = np.array([0.229, 0.224, 0.225], np.float32)

    def __init__(self, pairs, lut, size, train, reduce=1):
        self.pairs, self.lut, self.size, self.train = pairs, lut, size, train  # size = (H, W)
        self.flag = {1: cv2.IMREAD_COLOR, 2: cv2.IMREAD_REDUCED_COLOR_2, 4: cv2.IMREAD_REDUCED_COLOR_4}[reduce]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        ip, lp = self.pairs[i]
        img = cv2.cvtColor(cv2.imread(ip, self.flag), cv2.COLOR_BGR2RGB)
        raw = np.array(Image.open(lp))  # PIL keeps palette indices (Mapillary); cv2 would colorise
        if raw.ndim == 3:
            raw = raw[..., 0]
        lab = self.lut[raw.astype(np.int64)]
        if lab.shape[:2] != img.shape[:2]:
            lab = cv2.resize(lab, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        H, W = self.size
        if self.train:
            s = random.uniform(0.5, 1.5) * max(H / img.shape[0], W / img.shape[1])
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
            lab = cv2.resize(lab, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            ph, pw = max(0, H - img.shape[0]), max(0, W - img.shape[1])
            if ph or pw:
                img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
                lab = cv2.copyMakeBorder(lab, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=IGNORE)
            y, x = random.randint(0, img.shape[0] - H), random.randint(0, img.shape[1] - W)
            img, lab = img[y:y + H, x:x + W], lab[y:y + H, x:x + W]
            if random.random() < 0.5:  # left/right flip keeps semantics (no left/right classes)
                img, lab = img[:, ::-1], lab[:, ::-1]
            img = np.clip(img.astype(np.float32) * random.uniform(0.6, 1.4) + random.uniform(-25, 25), 0, 255)
            if random.random() < 0.2:
                img = cv2.GaussianBlur(img, (5, 5), 0)
        else:
            img = cv2.resize(img, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            lab = cv2.resize(lab, (W, H), interpolation=cv2.INTER_NEAREST)
        img = (img / 255.0 - self.MEAN) / self.STD
        return torch.from_numpy(img.transpose(2, 0, 1).copy()).float(), torch.from_numpy(lab.astype(np.int64).copy())


def dice_loss(logits, target, n_cls):
    valid = target != IGNORE
    t = torch.where(valid, target, 0)
    p = logits.softmax(1) * valid[:, None]
    oh = F.one_hot(t, n_cls).permute(0, 3, 1, 2).float() * valid[:, None]
    inter = (p * oh).sum((0, 2, 3))
    den = p.sum((0, 2, 3)) + oh.sum((0, 2, 3))
    return 1 - ((2 * inter + 1) / (den + 1)).mean()


@torch.no_grad()
def evaluate(model, loader, n_cls, device):
    model.eval()
    conf = torch.zeros(n_cls, n_cls, dtype=torch.long, device=device)
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(pixel_values=x).logits
        pred = F.interpolate(lg.float(), size=y.shape[-2:], mode="bilinear", align_corners=False).argmax(1)
        m = y != IGNORE
        conf += torch.bincount(y[m] * n_cls + pred[m], minlength=n_cls ** 2).view(n_cls, n_cls)
    conf = conf.double()
    iou = conf.diag() / (conf.sum(0) + conf.sum(1) - conf.diag()).clamp(min=1)
    present = conf.sum(1) > 0
    w = torch.tensor(WALKABLE_IDS, device=device)
    gt_w = conf[w].sum()                          # pixels whose GT is walkable
    tp_w = conf[w][:, w].sum()                    # GT walkable predicted walkable (any walkable class)
    pred_w = conf[:, w].sum()
    model.train()
    return {"miou": float(iou[present].mean()), "per_class_iou": {COMMON[i]: round(float(iou[i]), 4)
                                                                 for i in range(n_cls) if present[i]},
            "walkable_recall": float(tp_w / gt_w.clamp(min=1)),
            "walkable_precision": float(tp_w / pred_w.clamp(min=1)),
            "false_walkable_rate": float((pred_w - tp_w) / pred_w.clamp(min=1))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/segmentation.yaml")
    a = ap.parse_args()
    c = yaml.safe_load(open(a.config))
    torch.manual_seed(c.get("seed", 0))
    random.seed(c.get("seed", 0))
    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

    size = tuple(c["train_size"])
    tr_sets, va_sets = [], []
    for s in c["train_sources"]:
        pairs, lut = list_source(s)
        tr_sets.append(SegDataset(pairs, lut, size, True, s.get("reduce", 1)))
        print("train", s["kind"], len(pairs))
    for s in c["val_sources"]:
        pairs, lut = list_source(s)
        va_sets.append((s.get("name", s["kind"]), SegDataset(pairs, lut, tuple(c["val_size"]), False,
                                                             s.get("reduce", 1))))
        print("val", s["kind"], len(pairs))
    tl = DataLoader(ConcatDataset(tr_sets), batch_size=c["batch"], shuffle=True, num_workers=c["workers"],
                    drop_last=True, pin_memory=True, persistent_workers=True)
    vls = [(n, DataLoader(d, batch_size=8, num_workers=8)) for n, d in va_sets]

    n_cls = len(COMMON)
    model = SegformerForSemanticSegmentation.from_pretrained(
        c["base_model"], num_labels=n_cls, id2label=dict(enumerate(COMMON)),
        label2id={n: i for i, n in enumerate(COMMON)}, ignore_mismatched_sizes=True).cuda()
    opt = torch.optim.AdamW([{"params": model.segformer.parameters(), "lr": c["lr"]},
                             {"params": model.decode_head.parameters(), "lr": c["lr"] * 10}],
                            weight_decay=0.01)
    total = c["epochs"] * len(tl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[c["lr"], c["lr"] * 10], total_steps=total,
                                                pct_start=0.05)
    out_dir = os.path.join(c["project"], c["name"])
    os.makedirs(out_dir, exist_ok=True)
    best, hist, t0, step = -1, [], time.time(), 0
    for ep in range(c["epochs"]):
        for x, y in tl:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(pixel_values=x).logits
            lg = F.interpolate(lg.float(), size=y.shape[-2:], mode="bilinear", align_corners=False)
            loss = F.cross_entropy(lg, y, ignore_index=IGNORE)
            if c.get("dice_weight", 0):
                loss = loss + c["dice_weight"] * dice_loss(lg, y, n_cls)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            if step % 50 == 0:
                print(f"ep {ep} step {step}/{total} loss {loss.item():.4f}", flush=True)
        res = {n: evaluate(model, vl, n_cls, "cuda") for n, vl in vls}
        key = float(np.mean([r["miou"] for r in res.values()]))  # best = mean mIoU over all val sets
        hist.append({"epoch": ep, **{n: {k: v for k, v in r.items() if k != "per_class_iou"} for n, r in res.items()}})
        print(json.dumps(hist[-1]), flush=True)
        if key > best:
            best = key
            model.save_pretrained(os.path.join(out_dir, "best"))
            AutoImageProcessor.from_pretrained(c["base_model"]).save_pretrained(os.path.join(out_dir, "best"))
            json.dump({"epoch": ep, "val": res}, open(os.path.join(out_dir, "best_metrics.json"), "w"), indent=2)
    rec = {"module": "path_segmentation", "base_model": c["base_model"], "config": c, "best_val_miou": best,
           "history": hist, "train_time_min": round((time.time() - t0) / 60, 1),
           "gpu": torch.cuda.get_device_name(0), "checkpoint": os.path.join(out_dir, "best")}
    os.makedirs("evaluation/reports", exist_ok=True)
    json.dump(rec, open(f"evaluation/reports/segmentation_{c['name']}.json", "w"), indent=2)


if __name__ == "__main__":
    main()
