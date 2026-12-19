"""Gravity-based upright rotation: pixel/vector/bbox round trips."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from server.orientation import OrientationTracker, rot_K, rot_vec, unrot_bbox_norm, unrot_point  # noqa: E402


def test_k_choice_and_hysteresis():
    t = OrientationTracker()
    assert t.update(np.array([0, 0.9, 0.4])) == 0
    assert t.update(np.array([-0.9, 0.0, 0.4])) == 1      # down = image left → rotate CCW
    assert t.update(np.array([-0.6, 0.6, 0.4])) == 1      # ~45°: keep previous
    assert t.update(np.array([0.95, 0.0, 0.3])) == 3
    assert t.update(np.array([0, -0.9, 0.4])) == 2


def test_gravity_points_down_after_rotation():
    for g in ([-0.9, 0, 0.4], [0.9, 0, 0.4], [0, -0.9, 0.4], [0, 0.9, 0.4]):
        k = OrientationTracker().update(np.array(g))
        r = rot_vec(np.array(g), k)
        assert r[1] > 0.8 and abs(r[0]) < 0.2


def test_pixel_round_trip():
    h, w = 640, 480
    img = np.zeros((h, w), np.uint8)
    img[100, 30] = 255                                   # (x=30, y=100)
    for k in range(4):
        rot = np.rot90(img, k)
        yy, xx = np.argwhere(rot == 255)[0]
        x, y = unrot_point(float(xx), float(yy), w, h, k)
        assert (round(x), round(y)) == (30, 100), k


def test_bbox_round_trip_and_K():
    b = [0.1, 0.2, 0.3, 0.6]
    img = np.zeros((100, 200), np.uint8)
    img[20:60, 20:60] = 1
    for k in range(4):
        rot = np.rot90(img, k)
        ys, xs = np.nonzero(rot)
        H, W = rot.shape
        nb = [xs.min() / W, ys.min() / H, (xs.max() + 1) / W, (ys.max() + 1) / H]
        ob = unrot_bbox_norm(nb, k)
        assert np.allclose(ob, [20 / 200, 20 / 100, 60 / 200, 60 / 100], atol=0.02), (k, ob)
    K = np.array([[500, 0, 239.5], [0, 500, 319.5], [0, 0, 1]], np.float32)
    K1 = rot_K(K, 480, 640, 1)
    assert np.allclose([K1[0, 2], K1[1, 2]], [319.5, 239.5])
    _ = b
