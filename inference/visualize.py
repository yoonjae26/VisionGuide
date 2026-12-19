"""Overlay rendering for demo/debug (spec §6.3 Demo UI elements, server-side version)."""
from __future__ import annotations

import cv2
import numpy as np

from inference.label_mapping import COMMON

PALETTE = np.array([
    [0, 200, 0],      # floor
    [0, 255, 160],    # sidewalk
    [128, 64, 128],   # road
    [255, 0, 255],    # stairs
    [255, 200, 0],    # curb
    [60, 120, 30],    # grass
    [120, 120, 120],  # wall
    [255, 60, 60],    # obstacle
    [0, 0, 0],        # other
    [150, 220, 90],   # alley
    [255, 255, 0],    # tactile_paving
    [255, 255, 255],  # crosswalk
], dtype=np.uint8)


def _put(img, text, org, scale=0.6, color=(255, 255, 255)):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def render_overlay(rgb: np.ndarray, out: dict, alpha: float = 0.35) -> np.ndarray:
    """Returns BGR image with segmentation, corridor centerline, boxes, stair edges, status."""
    h, w = rgb.shape[:2]
    vis = rgb.copy()
    seg = out.get("_seg_classes")
    if seg is not None:
        color = PALETTE[seg]
        m = seg != COMMON.index("other")
        vis[m] = (vis[m] * (1 - alpha) + color[m] * alpha).astype(np.uint8)
    vis = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)

    p = out.get("path") or {}
    pts = p.get("centerline") or []
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        cv2.line(vis, (x0, y0), (x1, y1), (0, 255, 255), 3)
    cv2.line(vis, (w // 2, h - 1), (w // 2, int(h * 0.75)), (255, 255, 255), 1)

    for o in out.get("obstacles", []):
        x1, y1, x2, y2 = (np.array(o["bbox"]) * [w, h, w, h]).astype(int)
        col = (0, 0, 255) if o["position"] == "AHEAD" or o["in_path"] else (0, 165, 255)
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
        lab = f"{o['class']} {o['confidence']:.2f}"
        if o.get("distance_m") is not None:
            lab += f" {o['distance_m']:.1f}m"
        _put(vis, lab, (x1, max(15, y1 - 5)), 0.5)

    st = out.get("stairs") or {}
    for e in st.get("edges", []):
        col = (255, 0, 255) if e["type"] == "convex" else (255, 255, 0)
        cv2.line(vis, tuple(map(int, e["p1"])), tuple(map(int, e["p2"])), col, 3)

    y = 22
    status = [f"path: {p.get('status')} off={p.get('offset')} conf={p.get('confidence')}",
              f"stairs: det={st.get('detected')} p={st.get('present_prob')} dir={st.get('direction')} "
              f"edges={st.get('num_edges')}",
              f"proc {out.get('processing_ms')} ms"]
    g = out.get("guidance")
    if g:
        status.append(f"EVENT {g['event_type']} ({g['urgency']})")
    if out.get("camera_blocked"):
        status.insert(0, "CAMERA BLOCKED")
    for s in status:
        _put(vis, s, (8, y))
        y += 22
    return vis
