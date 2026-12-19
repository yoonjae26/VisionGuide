# VisionGuide brand guide

One identity for every VisionGuide release: v1 (stair-edge detector) and v2 (assistive app).

<p align="center"><img src="logo-light.svg" width="420" alt="VisionGuide logo"></p>

## Logo

The mark is a flight of stairs. The middle tread is drawn as the model sees it: a yellow
line between two keypoints, which is exactly what YOLO11n-pose predicts for each stair edge.
The arcs above it stand for the warning that reaches the user (sound, vibration).

| File | Use |
|---|---|
| `logo-mark.svg` | app icon, favicon, avatar (square) |
| `logo-light.svg` | mark + wordmark on light backgrounds |
| `logo-dark.svg` | mark + wordmark on dark backgrounds |
| `banner-light.svg`, `banner-dark.svg` | README header (GitHub picks one by theme) |
| `social-preview.png` | GitHub social preview, 1280×640 |

Keep clear space around the mark of at least a quarter of its width. Do not recolor,
stretch, rotate or add effects to it.

## Colors

| Role | Name | Hex | Where |
|---|---|---|---|
| Primary | Guide Navy | `#14365C` | mark background, headings, text on light |
| Dark surface | Night Navy | `#0D1B2A` | dark banner, app dark mode |
| Signal | Edge Yellow | `#FFC629` | detected stair edges, the warning itself. Use on dark backgrounds only, it is too light for text on white |
| Safe | Clear Green | `#12A57A` | "no stairs / all clear", the word "Guide" on light |
| Alert | Alert Red | `#D9534F` | false alarms, errors |
| Text | Ink | `#1E2733` | body text |
| Text | Muted | `#5B6675` | captions, axes |
| Lines | Rule | `#D5DCE4` | borders, grid lines |
| Surface | Mist | `#F2F5F8` | cards, chips |

Navy and yellow are the high-contrast pair the product is built on: people with low vision
should be able to read every warning screen.

**Chart colors** for model versions (checked for color-blind separation; always label the
bars or lines directly, because orange is light on white):
`v1 #E07B39` · `v2 #3B7DD8` · `v3 #12A57A`.

## Type

`Segoe UI`, `Inter`, `Helvetica Neue` or Arial. Korean text: `Malgun Gothic` or `Pretendard`.
Wordmark: bold, tight letter-spacing, "Vision" in navy/white and "Guide" in green (light) or yellow (dark).

## Voice

- **Tagline:** *See the step ahead.* · 한 걸음 앞을 보는 안내.
- Plain words, concrete numbers ("0% false alarms", not "near-perfect").
- Write for the person walking, not for the model: "stairs ahead", not "class 0 detected".

## Regenerating assets

```bash
python docs/brand/build_brand.py .   # rewrites docs/brand/*.svg and docs/figures/*.svg
```
