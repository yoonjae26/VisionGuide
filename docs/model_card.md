# Model Card

All numbers below were produced by scripts in this repo on the GPU server (H200, GPU 0)
and are stored as JSON under `evaluation/reports/`. Example values in the spec are not
results. Nothing here has been validated on campus data or on a phone yet.

## 1. Stair boundary detector (Stage 2) — v1 and **v2 (deployed)**

| Field | Value |
|---|---|
| Base model | `yolo11n-pose.pt` (Ultralytics, AGPL-3.0) |
| Task | one instance per stair edge, 2 keypoints (endpoints), classes convex / concave |
| Data | Mendeley `p28ncjnvgk` v2 (CC BY 4.0), re-split by capture group (`stair_lines_yolo_v2`) |
| Config | `configs/stair.yaml` (200 epochs, 512 px, batch 64, seed 0) |
| Checkpoint | `runs/stair/yolo11n_pose_lines_v1/weights/best.pt` (sha256 in report) |
| Train time | 11.5 min |
| Report | `evaluation/reports/stair_boundary_yolo11n_pose_lines_v1.json`, `stair_eval_v1*.json` |

Held-out **test** split (368 images, 2,821 edges, capture groups unseen in training):

| Metric | Value |
|---|---|
| pose mAP50 / mAP50-95 | 0.955 / 0.934 |
| box mAP50 / mAP50-95 | 0.925 / 0.724 |
| box precision / recall | 0.904 / 0.879 |
| edge recall / precision (Chamfer ≤ 10 px) | 0.754 / 0.810 |
| median line-position error (Chamfer) | 3.6 px @ 512 px |
| convex/concave correct on matched edges | 98.3 % |
| single-frame stair presence, ≥2 edges: recall / false-alarm on 1,000 COCO-val non-stair images | 0.984 / **0.246** |

**v2 `yolo11n_pose_lines_v2_neg`** (deployed): same recipe + 355 caption-filtered COCO-train
negatives in train only. Test: pose mAP50 0.955, edge R/P (Chamfer) 0.759 / 0.835,
presence ≥2 edges recall 0.978, false alarms **0.5 % on COCO val, 0.9 % on NYU test** (indoor,
cross-domain). v3 with 3,000 negatives is queued (needs the re-downloaded COCO train).

v1 problem: the training data contains only stair images, so the detector fires on
non-stair structure (false alarms 24.6 % at ≥2 edges, 13.1 % at ≥3). v2 adds caption-filtered
COCO negatives to train only. Temporal confirmation (3 of 6 frames)
in `StairDetector` further reduces frame-level false alarms; per-minute false-alarm rate
still has to be measured on real walking video.

### Stage 3–4 geometry (no learned weights)

Edges → sensor depth → 3D (intrinsics) → gravity-aligned height vs forward distance → slope sign.
154 independent RGB-D test frames with manual labels (report `stair_direction_*.json`):

| Edges | Depth | Gravity | Decided | Correct when decided |
|---|---|---|---|---|
| v2 | RealSense | accelerometer | 81 % | 98.8 % (1 UP→DOWN, 0 DOWN→UP) |
| v1 | RealSense | accelerometer | 77 % | 100 % (label pass 2) / 92.7 % (pass 1) |
| v1 | RealSense | none | 61 % | 100 %, but no DOWN ever detected |
| v1 | DA-V2 mono | accelerometer | 66 % | 98.6 % |

Riser height estimate: median 16.4 cm (p10–p90 13.7–18.9 cm) — plausible, but no ground truth.
Labels are single-annotator; 6 labels were revised after model disagreement (both reported).

### Quantization (v2, test split, batch 1, H200) — `evaluation/reports/quantization_stair_v2.json`

| Format | pose mAP50 | pose mAP50-95 | box recall | inference ms | file MB |
|---|---|---|---|---|---|
| PyTorch FP16 | 0.956 | 0.933 | 0.885 | 4.66 | 5.4 |
| ONNX FP32 | 0.946 | 0.876 | 0.814 | 2.88 | 10.4 |
| TensorRT FP16 | 0.946 | 0.876 | 0.814 | 0.65 | 32.3 |
| TensorRT INT8 (PTQ) | 0.937 | 0.875 | 0.788 | 0.64 | 23.2 |

The drop already appears at ONNX FP32 (before any quantization) → export/post-processing
difference to investigate before trusting exported models. INT8 costs a further 2.6 pt box
recall. On an H200 INT8 brings no speed gain over FP16; edge devices must be measured on-device.

## 2. Korean guidance LLM — `exaone24b_lora_v1`

| Field | Value |
|---|---|
| Base | `LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct` (EXAONE AI Model License — research use; check before any commercial use) |
| Method | LoRA r=16, α=32, all attention + MLP projections, 3 epochs, lr 2e-4, bf16 (`configs/korean_llm.yaml`) |
| Data | 1,600 synthetic event→sentence pairs (`build_korean_guidance_dataset.py`) |
| Train time | 1.4 min; best eval loss 0.087 |
| Adapter | `runs/korean_llm/exaone24b_lora_v1/best_adapter` |

Test (200 synthetic events, `evaluation/reports/korean_guidance_eval_v1.json`):

| | validator pass (no invented distance/side/direction, ≤ 60 chars) | keyword correct | mean chars | latency p50 / p95 (H200, bf16, greedy) |
|---|---|---|---|---|
| fixed template | 100 % | 100 % | 24.4 | ~0 ms |
| EXAONE base | 35 % | 88 % | 63.2 | 526 / 827 ms |
| EXAONE + LoRA | 100 % | 100 % | 24.1 | 350 / 512 ms |

Caveats: test events come from the same generator as training (in-distribution), so this
shows format/grounding learning, not open-ended robustness; no human naturalness rating
yet. Runtime still validates every LLM output and falls back to the template; critical
events never use the LLM. Given the template already scores 100 %, the LLM is optional.

## 3. Pretrained baselines (not fine-tuned)

| Module | Checkpoint | Notes |
|---|---|---|
| Obstacles | `yolo11n.pt` (COCO-80) | restricted to walking-safety classes in `inference/detector.py` |
| Path segmentation | `segformer_b0_joint_aihub_ade_mapillary_v2` (from `nvidia/segformer-b0-finetuned-ade-512-512`) | Fine-tuned on AIHub 인도보행 surface + ADE20K + Mapillary Vistas v2.0, 12-class schema v2. AIHub test walkable IoU 0.937 (FA 3.7 %), NYU floor IoU 0.819, Mapillary val walkable IoU 0.615. Mapillary research-only licence applies |
| Metric depth | `depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf` | NYU test (654, no scale alignment): AbsRel 0.218, RMSE 0.652 m, δ1 0.669; median-scaled AbsRel 0.090 → good shape, ~15 % scale over-estimate. Distances are **not spoken** until calibrated on campus |

End-to-end server pipeline on 100 COCO-val images (640 px, H200, fp16, depth every 2nd
frame): total 46 ms mean / 102 ms p95 per frame; segmentation 15 ms, detection 13 ms,
depth ~60 ms when it runs; peak GPU memory 223 MB
(`runs/baseline/coco_val_100/summary.json`). WebSocket loopback test (80 frames @ 8 FPS):
0 dropped, RTT 68 ms p50 / 158 ms p95 (no Wi-Fi in the loop).
