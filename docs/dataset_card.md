# Dataset Card (Task 2 — dataset audit)

Data root: `data/raw/<name>`. Audited 2026-11-21.
"Licence" is what the source page states on that date — re-check before any
redistribution or commercial use. Nothing here grants commercial-use rights.

## Status overview

| Pri | Dataset | Purpose | Access | Status |
|---|---|---|---|---|
| P0 | StairNet (IEEE DataPort) | stair/flat classification | **IEEE DataPort subscription + login** | ⛔ blocker — not downloaded |
| P0 | Stair dataset with depth maps (Mendeley `p28ncjnvgk` v2) | stair edge lines | public, CC BY 4.0 | ✅ downloaded, converted |
| P0 | Campus custom data | domain adaptation / test | to be collected | ⏳ not started (needs capture) |
| P0 | Cityscapes | outdoor sidewalk segmentation | **account registration** | ⛔ blocker |
| P0 | Mapillary Vistas | outdoor sidewalk segmentation | **request form, non-commercial research** | ⛔ blocker |
| P1 | RGB-D stair dataset (Mendeley `6kffmjt7g2` v1) | stair surface + depth | public, CC BY 4.0 | ✅ downloaded; test split used for direction eval |
| P1 | Hypersim | indoor metric depth | public (Apple), CC BY-SA 3.0, ~1.9 TB | ⏸ not downloaded (selective download planned) |
| P1 | NYU Depth V2 (labeled) | indoor depth evaluation | public | ✅ downloaded (HTTPS), baseline evaluated |
| P1 | COCO 2017 | obstacle detection | public; annotations CC BY 4.0, images Flickr terms | ✅ val + annotations (zip-tested); ⚠ train over http:// was corrupted in transit → re-downloading over HTTPS into `coco_v2/` |
| P2 | ScanNet | indoor 3D/pose | **terms-of-use application** | ⛔ blocker |
| P2 | Bonn RGB-D stairs | geometry tests (no GT segmentation) | public | ✅ `stairs_bonn_v2.tar.bz2` → `extract_v2/` (first copy corrupt) |

No substitute dataset has been used in place of a blocked one.

## Stair dataset with depth maps — what the annotation really is

- Layout: `data/{train,val}/{images,depthes,labels}`; 2,388 train + 608 val, all 512×512 JPEG.
- Label line: `cls x1 y1 x2 y2` = one stair edge as two pixel endpoints.
  `cls 0` convex (step nosing), `cls 1` concave (inner corner). No boxes, no masks.
- **No up/down label, no riser height.** Direction must come from geometry/temporal cues
  or from our own annotation (spec §3.5).
- Depth `depthes/*.png`: 8-bit, 3 identical channels, per-image value range differs
  (e.g. 0–79 vs 0–255). **The scale is not documented → not usable as metric ground truth.**
  Used only qualitatively.
- File-name groups: `color_N`, `parkN`, `sh_N`, with variants `_l`, `_r`, `_night`
  (crops / photometric variants of the same capture).
- **Leakage in the original split:** 390 of the 497 val capture-groups also appear in train
  (as another variant). Evaluating on the original split would overstate accuracy.
  → Pooled and re-split by capture group (seed 0): train 2,283 / val 345 / test 368 images
  (17,516 / 2,519 / 2,821 edges). Converter: `scripts/prepare/stair_lines_to_yolo.py`,
  output `data/processed/stair_lines_yolo_v2/` with `splits/*.json` and `prepare_report.json`.

## RGB-D stair dataset — what it adds

- train/val (2,276 / 556) are the **same images** as the stair dataset above (no-light frames
  removed) plus tread/riser masks (gray 255 = tread, 128 = riser). Any combined use must reuse
  the capture-group split.
- **test (154 frames, 640×480) is new and independent**: RGB, 8-bit depth, point clouds (.pcd/.ply)
  and `Extrinsics_N.txt = min_mm max_mm ax ay az`. We verified depth_m = png/255·max_mm/1000
  against the clouds, and (ax, ay, az) is an accelerometer reading (|a| ≈ 9.5 m/s²) →
  gravity = −a/|a|. Intrinsics are not shipped; estimated from the clouds as
  fx≈612.3, fy≈611.6, cx≈322.1, cy≈233.9.
- Direction labels for this test split were added by us:
  `data/annotations/rgbd_stair_test_direction_labels.json` (UP 74 / DOWN 32 / UNCLEAR 48 after
  pass 2; single annotator — needs an independent check).

## COCO 2017 subset (obstacles)

16 classes: person, bicycle, motorcycle, car, bus, truck, chair, bench, table (dining table),
backpack, handbag, suitcase, potted plant, traffic light, stop sign, fire hydrant.
Images without these classes kept as negatives at 10 %. COCO val2017 = validation;
the real test set for walking safety must be campus data (spec §8.2).
Campus-only classes (trash bin, signboard, glass door, fire extinguisher, construction
barrier, low/overhead obstacle, handrail, umbrella stand) need `campus_custom` labels.

## Common segmentation schema

`configs/label_schema.yaml`: floor, sidewalk, road, stairs, curb, grass, wall, obstacle, other
(walkable = floor ∪ sidewalk). Source classes are mapped by name
(`inference/label_mapping.py`), so Cityscapes / Mapillary / ADE20K can share it.
`landing` is not annotated in any public set → only from campus labels.

## Korean guidance dataset (built here)

`scripts/prepare/build_korean_guidance_dataset.py` → 2,000 event→sentence pairs
(train 1,600 / val 200 / test 200), 24 event types, paraphrase pools; every output
passes the runtime validator (no invented distance / side / stair direction).
Synthetic: the test split shares the generator with train, so it measures format and
grounding, not real-user naturalness (human rating still to do).

## Campus data plan (not collected yet)

Per spec §3.1-C / §3.4-D: 500–1,500 images across locations, lighting, angles; split by
location/session; metadata per sample (image_id, capture_session, location_id, camera_id,
timestamp, intrinsics, pose, depth_scale, lighting, indoor/outdoor, weather, label_version,
source_dataset, license). Stair riser height measured by tape on site (the ~16 cm value is
a reference to verify, not a constant). Consent / retention / deletion procedure needed
before recording people (spec §15-7).
