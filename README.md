<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/banner-dark.svg">
    <img src="docs/brand/banner-light.svg" alt="VisionGuide: real-time stair warnings for people who are blind or have low vision" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/yoonjae26/VisionGuide/releases"><img src="https://img.shields.io/badge/release-v2.0-14365C?style=flat-square" alt="release v2.0"></a>
  <img src="https://img.shields.io/badge/status-research%20prototype-FFC629?style=flat-square&labelColor=14365C" alt="research prototype">
  <img src="https://img.shields.io/badge/iOS-ARKit%20%2B%20LiDAR-14365C?style=flat-square" alt="iOS ARKit + LiDAR">
  <img src="https://img.shields.io/badge/model-YOLO11n--pose-FFC629?style=flat-square&labelColor=14365C" alt="YOLO11n-pose">
  <img src="https://img.shields.io/badge/TensorRT-FP16-12A57A?style=flat-square&labelColor=14365C" alt="TensorRT FP16">
  <img src="https://img.shields.io/badge/python-3.12-14365C?style=flat-square" alt="Python 3.12">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-5B6675?style=flat-square" alt="MIT license"></a>
</p>

<p align="center">
  <a href="#the-app-v2">App</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#v1-stair-detector-results">v1 results</a> ·
  <a href="#v2-system-results">v2 results</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#weights-and-demos">Weights</a> ·
  <a href="#roadmap">Roadmap</a> ·
  <a href="docs/brand/BRAND.md">Brand</a>
</p>

**VisionGuide** is a walking assistant for people who are blind or have low vision. An iPhone
streams its camera and LiDAR to a GPU server, which finds stairs, obstacles and the walkable path,
decides what is dangerous, and sends back one short Korean sentence that the phone speaks aloud.

| Release | What it is |
|---|---|
| [**v1.0**](https://github.com/yoonjae26/VisionGuide/releases/tag/v1.0) · Stair-edge detector | YOLO11n-pose model, experiments E1–E4, TensorRT export, weights |
| [**v2.0**](https://github.com/yoonjae26/VisionGuide/releases/tag/v2.0) · App prototype | iPhone app, streaming server, safety engine, Korean guidance |

<table>
  <tr>
    <td align="center" width="25%"><h2>0%</h2>false alarms on images<br>with no stairs<br><sub>was 24.7% in v1</sub></td>
    <td align="center" width="25%"><h2>96.7%</h2>of stairs caught<br>at threshold 0.35<br><sub>98.6% at 0.2</sub></td>
    <td align="center" width="25%"><h2>0.68 ms</h2>per frame with<br>TensorRT FP16<br><sub>9× faster than PyTorch</sub></td>
    <td align="center" width="25%"><h2>346 FPS</h2>end to end, including<br>pre- and post-processing<br><sub>a camera needs 30</sub></td>
  </tr>
</table>

<p align="center">
  <img src="docs/media/demo_v1_vs_v3.gif" width="80%" alt="v1 and v3 side by side on a plain floor">
  <br><sub><b>Left: v1</b> (no negative images) sees phantom stair edges on a plain floor. <b>Right: v3</b> (3,000 negatives) stays silent.</sub>
</p>

## The app (v2)

<table>
  <tr>
    <td align="center" width="33%"><img src="docs/media/app_stairs.gif" width="240" alt="App guiding down stairs"><br><sub>Going down: <i>천천히 한 계단씩 내려가세요. 난간을 잡으세요.</i></sub></td>
    <td align="center" width="33%"><img src="docs/media/app_screen_50.jpg" width="240" alt="App asking the user to stop"><br><sub>Stairs ahead: <i>잠시 멈춰 주세요. 주변을 확인해 주세요.</i></sub></td>
    <td align="center" width="33%"><img src="docs/media/app_end_of_stairs.gif" width="240" alt="App at the end of stairs"><br><sub>Going up, then <i>계단이 끝난 것으로 확인됩니다.</i></sub></td>
  </tr>
</table>

Full demo videos (faces and screens blurred) are in the [v2.0 release](https://github.com/yoonjae26/VisionGuide/releases/tag/v2.0):
`VisionGuide_demo_blurred.mp4` (38 s, narrated) and `VisionGuide_walk_external_blurred.mp4` (2 min 20 s, outside view).

The phone **speaks** each sentence (works in silent mode), **vibrates** on critical events for users
who cannot hear well, and shows the sentence as a large **caption**. Double-tap asks
"what is around me?" (주변 설명).

> **Prototype status.** The app was built with a free Apple developer account, so installed
> copies expire after 7 days. The source is complete: build it yourself with Xcode
> ([ios/VisionGuide/README.md](ios/VisionGuide/README.md)), or run the server-side pipeline on a video
> without any phone ([docs/RUNNING.md](docs/RUNNING.md)).

## Architecture

<p align="center"><img src="docs/figures/architecture.svg" width="100%" alt="iPhone sends camera and LiDAR frames to a GPU server running stair, obstacle, path and depth models, a safety engine and Korean guidance, and gets back a sentence to speak"></p>

| Part | Code | Notes |
|---|---|---|
| iPhone app | [`ios/VisionGuide`](ios/VisionGuide) | SwiftUI + ARKit, LiDAR depth, AVSpeech, haptics |
| Server | [`server/`](server) | FastAPI WebSocket, always processes the newest frame, drops stale results |
| Perception | [`inference/`](inference) | stair edges (v1 model), obstacles, path segmentation, depth, temporal fusion |
| Decisions | [`navigation/`](navigation) | safety engine, stair direction from depth + gravity, guidance director |
| Language | [`language/`](language) | Korean templates; optional LoRA LLM, every output validated, never used for critical events |

## How the stair detector works (v1)

<p align="center"><img src="docs/figures/pipeline.svg" width="100%" alt="Camera to YOLO11n-pose to alarm rule to stair warning; v2 adds a Korean voice app"></p>

Each stair edge is predicted as a line with **two keypoints**, so the model learns the shape of a
step, not just a box around the staircase. A warning fires when **at least 2 edges** have
**confidence ≥ 0.35**.

## v1 stair detector results

A stair warning can fail in three ways, and v1 measures all three with one script,
[`experiments/yolo_safety_experiments.py`](experiments/yolo_safety_experiments.py):

| Failure | What the user feels | Metric |
|---|---|---|
| Stairs, but no warning | a fall | **recall** |
| Warning, but no stairs | "the boy who cried wolf": real warnings get ignored | **false alarm rate** |
| Warning too late | the step is already under the foot | **time per frame** |

### E1 · Teaching the model what is *not* a stair

<img src="docs/figures/e1_false_alarms.svg" width="100%" alt="False alarms: v1 24.7% and 27.4%, v2 0.5% and 0.9%, v3 0% and 0%">

v1 was trained only on stair photos, so it warned on **one in four** images that had no stairs.
Adding photos with no stairs to training ("hard negatives") removed the false alarms, while recall
and mAP50 stayed about the same (v3 mAP50: 0.961).

### E2 · Choosing the threshold

<img src="docs/figures/e2_threshold.svg" width="100%" alt="Threshold sweep for v1 and v3">

For v1, the only way to stop false alarms is a high threshold (0.7), which drops recall to about
70%. v3 has no such trade-off: at **0.2** it still has **0% false alarms** and catches **98.6%** of stairs.

### E3 · Is it fast enough?

<img src="docs/figures/e3_speed.svg" width="100%" alt="Speed per frame: PyTorch FP32 6.05 ms, FP16 6.54 ms, TensorRT FP16 0.68 ms">

A 30 fps camera gives 33 ms per frame. With TensorRT the whole pipeline uses 2.9 ms of it,
which leaves the rest for depth, guidance and speech in v2.

### E4 · Where it still fails

v3 misses **12 of 368** test images with stairs. Most are night shots or close-ups where only one
edge is visible, so the "≥ 2 edges" rule cannot fire.

<details>
<summary><b>Show example images</b> (hits, misses, false alarms)</summary>

**v3 hits**
<img src="experiments/results/E4_v3_hits.jpg" width="100%" alt="v3 hits">

**v3 misses**
<img src="experiments/results/E4_v3_misses.jpg" width="100%" alt="v3 misses">

**False alarms: v1 vs v3 on the same images**
<img src="experiments/results/E4_false_alarm_v1_vs_v3.jpg" width="100%" alt="v1 vs v3 false alarms">

</details>

## v2 system results

Measured on the GPU server with the scripts in this repo (details in [docs/model_card.md](docs/model_card.md)).

| What | Result |
|---|---|
| End-to-end server pipeline | **46 ms** mean, 102 ms p95 per frame (640 px, FP16, depth every 2nd frame), 223 MB GPU |
| WebSocket round trip | **68 ms** p50, 158 ms p95, 0 dropped frames (80 frames at 8 FPS, loopback) |
| Stair direction (up/down) from LiDAR-style depth + gravity | decided on 81% of 154 RGB-D frames, **98.8% correct** when decided |
| Walkable-path segmentation (SegFormer-B0) | walkable IoU **0.937** on AIHub sidewalk test, 0.819 floor IoU on NYU indoor |
| Korean guidance, EXAONE 2.4B + LoRA | **100%** pass the safety validator (base model: 35%), 350 ms p50 |
| Safety rules | 39 unit tests (`pytest tests`) |

**Design choices that came out of these numbers**

- Fixed Korean templates also pass 100% at ~0 ms, so the LLM is **optional**; critical warnings always use templates.
- Monocular depth over-estimates distance by about 15%, so **distances are not spoken** unless LiDAR depth is available.
- A stair warning needs the edge to be seen in 3 of 6 frames, which removes single-frame flicker.

## Quick start

```bash
pip install -r requirements.txt
```

```python
from ultralytics import YOLO

model = YOLO("stair_v3.pt")                 # from the v1.0 release
r = model("street.jpg", conf=0.35)[0]
edges = r.keypoints.xy                      # one (2, 2) line per stair edge
print("STAIRS AHEAD" if len(edges) >= 2 else "clear")
```

Run the whole v2 pipeline on a video, or start the server for the app: see **[docs/RUNNING.md](docs/RUNNING.md)**.

```bash
python -m pytest -q tests                                                  # 39 safety-rule tests
python scripts/run_pipeline_offline.py --input walk.mp4 --out runs/demo    # overlays + guidance log
```

Reproduce the v1 experiments (needs the datasets below):

```bash
export VG_ROOT=/path/to/your/workdir   # folder that holds data/ and runs/ (default: current folder)

python experiments/yolo_safety_experiments.py --quick              # about 1 minute
python experiments/yolo_safety_experiments.py                      # full E1–E4
python experiments/yolo_safety_experiments.py --demo walk.mp4 --compare
```

## Weights and demos

All files are in the [**v1.0 release**](https://github.com/yoonjae26/VisionGuide/releases/tag/v1.0).

| File | Training negatives | mAP50 | Recall | False alarms (COCO / NYU) |
|---|---|---|---|---|
| `stair_v1.pt` | none | 0.955 | 98.4% | 24.7% / 27.4% |
| `stair_v2.pt` | +355 | 0.955 | 97.8% | 0.5% / 0.9% |
| **`stair_v3.pt`** ⭐ | +3,000 | **0.961** | 96.7% | **0% / 0%** |

`demo_v3.mp4` and `demo_v1_vs_v3.mp4` are the full-length demo videos.

**v2 weights are not distributed.** The path-segmentation model was fine-tuned on AIHub data, whose
terms restrict redistribution, and the Korean LoRA adapter is built on EXAONE (research-use license).
`configs/deployment.yaml` therefore uses public models (YOLO11n, SegFormer-B0 ADE20K, Depth Anything V2)
plus `stair_v3.pt`, so the server runs out of the box.

## Repository layout

```
configs/            training configs for v1 (stair.yaml), v2, v3
scripts/prepare/    dataset conversion and negative-image sampling
training/           train_stair.py
evaluation/         evaluate_stairs.py (edge matching, recall, mAP)
export/             ONNX / TensorRT export
experiments/        yolo_safety_experiments.py and its raw results (E1–E4)
ios/VisionGuide/    iPhone app (SwiftUI, ARKit, LiDAR, speech)
server/             FastAPI WebSocket server and web demo page
inference/          perception models and temporal fusion
navigation/         safety engine, stair direction, guidance director
language/           Korean templates, LLM adapter and validator
tests/              safety-rule unit tests
docs/               RUNNING, model card, dataset card, safety
docs/brand/         logo, banner, colors (BRAND.md)
docs/figures/       README charts
docs/media/         demo clips and GIF
```

## Data

Datasets are not included. Download them from their sources and follow each one's license:

- **Stairs:** [Stair dataset with depth maps](https://data.mendeley.com/datasets/p28ncjnvgk/2) (Mendeley, CC BY 4.0). Each label is one stair edge given as two endpoints; converted with `scripts/prepare/stair_lines_to_yolo.py`.
- **Negatives:** [COCO 2017](https://cocodataset.org/) images with no stairs, sampled by `scripts/prepare/add_stair_negatives.py`.
- **Indoor false-alarm test:** the NYU Depth v2 test split.
- **v2 path segmentation:** AIHub 인도보행 영상 (surface masks), ADE20K, Mapillary Vistas. See [docs/dataset_card.md](docs/dataset_card.md) for every dataset and its license.

## Roadmap

- [x] **v1 · Stair-edge detector:** model, experiments E1–E4, TensorRT export
- [x] **v2 · App prototype:** iPhone app, streaming server, safety engine, Korean voice guidance
- [ ] Lower the stair threshold to 0.2 and add night-time stair data
- [ ] Run the models on the phone (Core ML) so no server is needed
- [ ] Field test with blind and low-vision users, with their consent and a supervisor

## License

Code: [MIT](LICENSE). Datasets keep their own licenses (see [Data](#data)).
The weights were trained with [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0).

<p align="center"><img src="docs/brand/logo-mark.svg" width="48" alt=""><br><sub>VisionGuide · See the step ahead.</sub></p>
