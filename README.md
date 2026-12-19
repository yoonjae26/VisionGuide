# VisionGuide: real-time stair detection with YOLO

> **v1: model and experiments.** v2 (the VisionGuide assistive app) is coming next.

VisionGuide warns visually impaired walkers about stairs ahead. v1 is the detection
core: a **YOLO11n-pose** model that finds each stair edge as a line (two keypoints).
It raises an alarm when it sees **at least 2 edges with confidence ≥ 0.35**.

![v1 vs v3 on a flat floor](docs/media/demo_v1_vs_v3.gif)

*Left: v1 (trained without negatives) sees phantom edges on a plain floor.
Right: v3 (trained with 3,000 hard negatives) stays silent.*

## Results

A stair warning can fail in three ways: it stays silent on real stairs (**recall**),
it fires when there are no stairs (**false alarm rate**), or it fires too late (**speed**).
All three are measured by [`experiments/yolo_safety_experiments.py`](experiments/yolo_safety_experiments.py).

### E1: Before and after adding negative images

| Model | Training negatives | mAP50 | Stair recall | False alarms (COCO) | False alarms (NYU indoor) |
|---|---|---|---|---|---|
| v1 | none | 0.955 | 98.4% | **24.7%** | **27.4%** |
| v2 | +355 | 0.955 | 97.8% | 0.5% | 0.9% |
| v3 | +3,000 | **0.961** | 96.7% | **0%** | **0%** |

v1 alarmed on one in four images that had no stairs at all. Adding images with no stairs
to training ("hard negatives") removed the false alarms and kept recall about the same.

### E2: Threshold sweep

![threshold trade-off](experiments/results/E2_tradeoff.png)

- **v1:** to push its false alarms down to 1–3%, the threshold has to go up to 0.7. Recall then drops to about 70%.
- **v3:** even at a threshold of 0.2 it has 0% false alarms, and recall rises to 98.6%.

### E3: Speed (NVIDIA H200, 512×512, mean of 200 images)

| Backend | Model only | End to end | FPS |
|---|---|---|---|
| PyTorch FP32 | 6.05 ms | 8.4 ms | 119 |
| PyTorch FP16 | 6.54 ms | 9.0 ms | 111 |
| **TensorRT FP16** | **0.68 ms** | **2.9 ms** | **346** |

A 30 fps camera allows 33 ms per frame. With TensorRT the model uses about 2% of that.

### E4: Failure cases

v3 misses 12 of the 368 test images with stairs. Most are dark or night shots, or close-ups
where only one edge is visible. See [`E4_v3_misses.jpg`](experiments/results/E4_v3_misses.jpg).

## Repository layout

```
configs/            training configs for v1 (stair.yaml), v2, v3
scripts/prepare/    dataset conversion and negative-image sampling
training/           train_stair.py
evaluation/         evaluate_stairs.py (edge matching, recall, mAP)
export/             ONNX / TensorRT export
experiments/        yolo_safety_experiments.py and its results (E1–E4)
docs/media/         demo clips and GIF
```

## How to run

```bash
pip install -r requirements.txt
export VG_ROOT=/path/to/your/workdir   # folder that holds data/ and runs/ (default: current folder)

python experiments/yolo_safety_experiments.py --quick            # about 1 minute
python experiments/yolo_safety_experiments.py                   # full E1–E4
python experiments/yolo_safety_experiments.py --demo video.mp4 --compare
```

Weights (`best.pt` for v1, v2 and v3) and the full demo videos are attached to the
[v1.0 release](../../releases).

## Data

Datasets are not included. Download them from their sources and follow each one's license:
- **Stairs:** [Stair dataset with depth maps](https://data.mendeley.com/datasets/p28ncjnvgk/2) (Mendeley, CC BY 4.0). Each label is one stair edge given as two endpoints; it is converted with `scripts/prepare/stair_lines_to_yolo.py`.
- **Negatives:** [COCO 2017](https://cocodataset.org/) images with no stairs, sampled by `scripts/prepare/add_stair_negatives.py`.
- **Indoor false-alarm test:** the NYU Depth v2 test split.

## Roadmap

- [x] v1: stair-edge detector, experiments, TensorRT export
- [ ] Lower the threshold to 0.2, add night-time stair data, vote across several frames
- [ ] v2: VisionGuide app (camera, Korean voice guidance, navigation)

## License

Code: [MIT](LICENSE). Datasets keep their own licenses (see Data).
