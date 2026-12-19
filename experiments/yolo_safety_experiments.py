"""Final exam (Topic 5): real-time YOLO detection for walking safety.

Four experiments on the VisionGuide stair-edge detector (YOLO11n-pose, 2 keypoints per edge):
  E1  before/after fine-tuning   : v1 (no negatives) vs v2 (+355 negatives) vs v3 (+3,000 negatives)
  E2  confidence-threshold sweep : stair recall vs false-alarm rate, 0.05..0.95
  E3  speed                      : PyTorch FP32 / FP16 vs TensorRT FP16 (ms per frame, FPS)
  E4  qualitative + error cases  : image grids (v1 false alarm vs v3, v3 hits, v3 misses)

"Alarm" = the app speaks a stair warning = at least MIN_EDGES edges with confidence >= threshold.
Positives : stair test split (368 images, split by capture group so no leakage from train).
Negatives : COCO val2017 (1,000 images, captions mentioning stairs removed) + NYU Depth V2 test (654 indoor rooms).

Usage:
  python yolo_safety_experiments.py --out <dir>               # all experiments
  python yolo_safety_experiments.py --quick                    # ~1 min live run for the video
  python yolo_safety_experiments.py --demo video.mp4 [--compare] --out d  # draw edges + FPS
"""
import argparse, glob, json, os, re, shutil, time

import cv2
import numpy as np

ROOT = os.environ.get("VG_ROOT", ".")
MODELS = {
    "v1 (no negatives)": f"{ROOT}/runs/stair/yolo11n_pose_lines_v1/weights/best.pt",
    "v2 (+355 negatives)": f"{ROOT}/runs/stair/yolo11n_pose_lines_v2_neg/weights/best.pt",
    "v3 (+3,000 negatives)": f"{ROOT}/runs/stair/yolo11n_pose_lines_v3_neg3k/weights/best.pt",
}
DATA = f"{ROOT}/data/processed/stair_lines_yolo_v2"
COCO_VAL = f"{ROOT}/data/raw/coco/val2017"
NYU = f"{ROOT}/data/processed/nyu_test_rgb"
IMGSZ, MIN_EDGES, DEPLOY_CONF = 512, 2, 0.35
THRESHOLDS = np.round(np.arange(0.05, 0.96, 0.05), 2)


def list_images(d):
    return sorted(f for e in ("jpg", "jpeg", "png") for f in glob.glob(os.path.join(d, f"*.{e}")))


def coco_negatives(limit=1000):
    """COCO val images whose captions never mention stairs/steps (so they are true negatives)."""
    imgs = list_images(COCO_VAL)
    caps = glob.glob(f"{ROOT}/data/raw/coco/**/captions_val2017.json", recursive=True)
    if caps:
        bad = {a["image_id"] for a in json.load(open(caps[0]))["annotations"]
               if re.search(r"\b(stair|stairs|staircase|steps|escalator)\b", a["caption"].lower())}
        imgs = [f for f in imgs if int(os.path.splitext(os.path.basename(f))[0]) not in bad]
    return imgs[:limit]


def edge_confidences(model, path):
    """Run YOLO once at a low threshold; return the confidence of every detected edge (+ keypoints)."""
    r = model.predict(path, imgsz=IMGSZ, conf=0.05, device=0, verbose=False)[0]
    conf = r.boxes.conf.cpu().numpy()
    kp = r.keypoints.xy.cpu().numpy() if r.keypoints is not None else np.zeros((0, 2, 2))
    return conf, kp


def alarm_rate(conf_lists, t):
    return float(np.mean([np.sum(c >= t) >= MIN_EDGES for c in conf_lists]))


def draw_edges(img, conf, kp, t=DEPLOY_CONF, color=(0, 230, 255)):
    out = img.copy()
    n = 0
    for c, (a, b) in zip(conf, kp):
        if c < t:
            continue
        n += 1
        cv2.line(out, tuple(map(int, a)), tuple(map(int, b)), color, 4)
        cv2.putText(out, f"{c:.2f}", (int(a[0]), int(a[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    alarm = n >= MIN_EDGES
    cv2.rectangle(out, (0, 0), (out.shape[1], 40), (0, 0, 200) if alarm else (40, 120, 40), -1)
    cv2.putText(out, f"{'STAIR ALARM' if alarm else 'no alarm'}  edges={n}", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    return out


def grid(tiles, cols, size=(480, 360)):
    tiles = [cv2.resize(t, size) for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    return np.vstack(rows)


def run_experiments(out):
    from ultralytics import YOLO
    os.makedirs(out, exist_ok=True)
    pos = list_images(f"{DATA}/images/test")
    negs = {"COCO-val": coco_negatives(), "NYU indoor": list_images(NYU)}
    print(f"positives {len(pos)} | " + " | ".join(f"{k} {len(v)}" for k, v in negs.items()))

    raw, summary, sweep_rows = {}, {}, []
    for name, w in MODELS.items():
        model = YOLO(w)
        # Official pose mAP on the held-out test split (ultralytics validator).
        m = model.val(data=f"{DATA}/data.yaml", split="test", imgsz=IMGSZ, device=0, verbose=False, plots=False)
        p = {"pos": [edge_confidences(model, f) for f in pos]}
        for k, files in negs.items():
            p[k] = [edge_confidences(model, f) for f in files]
        raw[name] = p
        cl = {k: [c for c, _ in v] for k, v in p.items()}
        summary[name] = {
            "pose_mAP50": round(float(m.pose.map50), 3), "pose_mAP50_95": round(float(m.pose.map), 3),
            "stair_recall@0.35": round(alarm_rate(cl["pos"], DEPLOY_CONF), 3),
            **{f"false_alarm_{k}@0.35": round(alarm_rate(cl[k], DEPLOY_CONF), 3) for k in negs},
        }
        for t in THRESHOLDS:
            sweep_rows.append({"model": name, "threshold": float(t), "recall": alarm_rate(cl["pos"], t),
                               **{f"false_alarm_{k}": alarm_rate(cl[k], t) for k in negs}})
        print(name, summary[name])

    # E1 + E2 tables
    json.dump(summary, open(f"{out}/E1_before_after.json", "w"), indent=2, ensure_ascii=False)
    with open(f"{out}/E2_threshold_sweep.csv", "w", encoding="utf-8") as f:
        keys = list(sweep_rows[0])
        f.write(",".join(keys) + "\n")
        for r in sweep_rows:
            f.write(",".join(str(round(r[k], 4)) if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")

    # E4 qualitative grids (deployment threshold 0.35)
    v1, v3 = raw["v1 (no negatives)"], raw["v3 (+3,000 negatives)"]
    neg_files = negs["COCO-val"] + negs["NYU indoor"]
    neg_v1 = v1["COCO-val"] + v1["NYU indoor"]
    neg_v3 = v3["COCO-val"] + v3["NYU indoor"]
    fa = [i for i, (c, _) in enumerate(neg_v1) if np.sum(c >= DEPLOY_CONF) >= MIN_EDGES]
    fa = sorted(fa, key=lambda i: -np.sum(neg_v1[i][0] >= DEPLOY_CONF))[:4]
    tiles = []
    for i in fa:
        img = cv2.imread(neg_files[i])
        tiles += [draw_edges(img, *neg_v1[i]), draw_edges(img, *neg_v3[i])]
    cv2.imwrite(f"{out}/E4_false_alarm_v1_vs_v3.jpg", grid(tiles, 2))
    hits = [i for i, (c, _) in enumerate(v3["pos"]) if np.sum(c >= DEPLOY_CONF) >= MIN_EDGES]
    miss = [i for i, (c, _) in enumerate(v3["pos"]) if np.sum(c >= DEPLOY_CONF) < MIN_EDGES]
    sel = hits[:: max(1, len(hits) // 6)][:6]
    cv2.imwrite(f"{out}/E4_v3_hits.jpg", grid([draw_edges(cv2.imread(pos[i]), *v3["pos"][i]) for i in sel], 3))
    if miss:
        cv2.imwrite(f"{out}/E4_v3_misses.jpg",
                    grid([draw_edges(cv2.imread(pos[i]), *v3["pos"][i]) for i in miss[:6]], 3))
    rel = lambda f: os.path.relpath(f, ROOT)  # keep machine paths out of the results
    json.dump({"false_alarm_examples": [rel(neg_files[i]) for i in fa], "v3_misses": [rel(pos[i]) for i in miss]},
              open(f"{out}/E4_cases.json", "w"), indent=2)

    speed(out, pos)
    plots(out, summary, sweep_rows, list(negs))


def speed(out, pos):
    """E3: mean latency of model forward pass (batch 1, 512 px) after warm-up."""
    from ultralytics import YOLO
    w = f"{out}/stair_v3.pt"
    shutil.copy(MODELS["v3 (+3,000 negatives)"], w)  # export next to the copy, not in runs/
    engine = YOLO(w).export(format="engine", half=True, imgsz=IMGSZ, device=0, verbose=False)
    imgs = [cv2.imread(f) for f in pos[:200]]
    res = {}
    for label, path, half in [("PyTorch FP32", w, False), ("PyTorch FP16", w, True), ("TensorRT FP16", engine, True)]:
        m = YOLO(path, task="pose")
        for im in imgs[:20]:
            m.predict(im, imgsz=IMGSZ, half=half, device=0, verbose=False)
        inf, tot = [], []
        for im in imgs:
            t0 = time.perf_counter()
            r = m.predict(im, imgsz=IMGSZ, half=half, device=0, verbose=False)[0]
            tot.append((time.perf_counter() - t0) * 1000)
            inf.append(r.speed["inference"])
        res[label] = {"model_ms": round(float(np.mean(inf)), 2), "end_to_end_ms": round(float(np.mean(tot)), 2),
                      "model_fps": round(1000 / float(np.mean(inf))), "end_to_end_fps": round(1000 / float(np.mean(tot)))}
        print(label, res[label])
    import torch
    res["gpu"] = torch.cuda.get_device_name(0)
    json.dump(res, open(f"{out}/E3_speed.json", "w"), indent=2)


def plots(out, summary, rows, neg_names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(summary)
    colors = ["#c0392b", "#e67e22", "#2471a3"]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(names))
    for j, k in enumerate(neg_names):
        vals = [summary[n][f"false_alarm_{k}@0.35"] * 100 for n in names]
        b = ax.bar(x + (j - 0.5) * 0.35, vals, 0.35, label=f"false alarm on {k}", color=["#c0392b", "#7f8c8d"][j])
        ax.bar_label(b, fmt="%.1f%%")
    ax.set_xticks(x, names)
    ax.set_ylabel("% of stair-free images that trigger a warning")
    ax.set_title("E1. False alarms before vs after adding negative images (threshold 0.35)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{out}/E1_false_alarm.png", dpi=160)

    fig, ax = plt.subplots(figsize=(8, 5))
    for n, c in zip(names, colors):
        r = [x for x in rows if x["model"] == n]
        fa = [100 * np.mean([x[f"false_alarm_{k}"] for k in neg_names]) for x in r]
        rc = [100 * x["recall"] for x in r]
        ax.plot(fa, rc, "-o", ms=3, color=c, label=n)
        d = [x for x in r if abs(x["threshold"] - DEPLOY_CONF) < 1e-6][0]
        ax.plot(100 * np.mean([d[f"false_alarm_{k}"] for k in neg_names]), 100 * d["recall"], "*", ms=16, color=c)
    ax.set_xlabel("false alarm rate on stair-free images (%)  <- better")
    ax.set_ylabel("stair recall (%)  better ->")
    ax.set_title("E2. Threshold sweep 0.05-0.95 (star = deployed 0.35)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{out}/E2_tradeoff.png", dpi=160)

    r = [x for x in rows if x["model"] == names[-1]]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot([x["threshold"] for x in r], [100 * x["recall"] for x in r], "-o", ms=3, label="stair recall", color="#2471a3")
    for k, c in zip(neg_names, ["#c0392b", "#7f8c8d"]):
        ax.plot([x["threshold"] for x in r], [100 * x[f"false_alarm_{k}"] for x in r], "-o", ms=3, label=f"false alarm {k}", color=c)
    ax.axvline(DEPLOY_CONF, ls="--", color="k")
    ax.set_xlabel("confidence threshold")
    ax.set_ylabel("%")
    ax.set_title("E2. v3: what the threshold changes")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{out}/E2_threshold_v3.png", dpi=160)


def quick(n=50):
    """Live version for the presentation video: ~1 minute, same metrics on a small random sample."""
    from ultralytics import YOLO
    rng = np.random.default_rng(0)
    pick = lambda xs: [xs[i] for i in sorted(rng.choice(len(xs), min(n, len(xs)), replace=False))]
    pos = pick(list_images(f"{DATA}/images/test"))
    neg = pick(coco_negatives()) + pick(list_images(NYU))
    print(f"[data] {len(pos)} stair images, {len(neg)} stair-free images (COCO + NYU)\n")
    print(f"{'model':24s} {'stair recall':>13s} {'false alarm':>12s}")
    for name, w in MODELS.items():
        m = YOLO(w)
        rc = alarm_rate([edge_confidences(m, f)[0] for f in pos], DEPLOY_CONF)
        fa = alarm_rate([edge_confidences(m, f)[0] for f in neg], DEPLOY_CONF)
        print(f"{name:24s} {rc*100:12.1f}% {fa*100:11.1f}%")
    print("\n[speed] mean of 100 frames, batch 1, 512 px")
    w = MODELS["v3 (+3,000 negatives)"]
    eng = f"{ROOT}/final_exam/results/stair_v3.engine"
    imgs = [cv2.imread(f) for f in pos]
    for label, path, half in [("PyTorch FP32", w, False), ("TensorRT FP16", eng, True)]:
        m = YOLO(path, task="pose")
        for im in imgs[:10]:
            m.predict(im, imgsz=IMGSZ, half=half, device=0, verbose=False)
        ms = np.mean([m.predict(imgs[i % len(imgs)], imgsz=IMGSZ, half=half, device=0, verbose=False)[0].speed["inference"]
                      for i in range(100)])
        print(f"{label:16s} {ms:6.2f} ms/frame  -> {1000/ms:6.0f} FPS")


def demo(video, out, weights=MODELS["v3 (+3,000 negatives)"], compare=False, max_sec=None):
    from ultralytics import YOLO
    model = YOLO(weights)
    base = YOLO(MODELS["v1 (no negatives)"]) if compare else None
    cap = cv2.VideoCapture(0 if video == "webcam" else video)
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
    wr, n_frames = None, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        r = model.predict(frame, imgsz=IMGSZ, conf=0.05, device=0, verbose=False)[0]
        ms = (time.perf_counter() - t0) * 1000
        kp = r.keypoints.xy.cpu().numpy() if r.keypoints is not None else np.zeros((0, 2, 2))
        vis = draw_edges(frame, r.boxes.conf.cpu().numpy(), kp)
        cv2.putText(vis, f"v3  {ms:.1f} ms  {1000 / ms:.0f} FPS", (10, vis.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        if base is not None:
            b = base.predict(frame, imgsz=IMGSZ, conf=0.05, device=0, verbose=False)[0]
            bk = b.keypoints.xy.cpu().numpy() if b.keypoints is not None else np.zeros((0, 2, 2))
            left = draw_edges(frame, b.boxes.conf.cpu().numpy(), bk)
            cv2.putText(left, "v1 (no negatives)", (10, left.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            vis = np.hstack([left, np.full((vis.shape[0], 8, 3), 255, np.uint8), vis])
        if max_sec and n_frames >= max_sec * fps_in:
            break
        n_frames += 1
        if wr is None:
            os.makedirs(out, exist_ok=True)
            wr = cv2.VideoWriter(f"{out}/demo_{'v1_vs_v3' if compare else 'v3'}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps_in,
                                 (vis.shape[1], vis.shape[0]))
        wr.write(vis)
    if wr:
        wr.release()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{ROOT}/final_exam/results")
    ap.add_argument("--demo", default=None, help="video path or 'webcam'")
    ap.add_argument("--compare", action="store_true", help="demo: v1 and v3 side by side")
    ap.add_argument("--max-sec", type=float, default=None)
    ap.add_argument("--quick", action="store_true", help="~1 min live run on 50+100 images")
    a = ap.parse_args()
    if a.quick:
        quick()
    elif a.demo:
        demo(a.demo, a.out, compare=a.compare, max_sec=a.max_sec)
    else:
        run_experiments(a.out)
