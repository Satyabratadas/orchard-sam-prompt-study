"""Unit tests for metrics, prompt simulation and the GrabCut baseline (no data or checkpoints needed)."""
import os, sys
import numpy as np
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from orchard_sam.metrics import iou, dice, boundary_f
from orchard_sam.prompts import center_click, jitter_click, circle_box, jitter_box, error_click
from orchard_sam.baselines import grabcut_box


def disk(H=60, W=80, cx=40, cy=30, r=12):
    yy, xx = np.mgrid[0:H, 0:W]
    return np.hypot(xx - cx, yy - cy) <= r


def test_metrics_perfect_and_disjoint():
    g = disk()
    assert iou(g, g) == 1.0 and dice(g, g) == 1.0 and boundary_f(g, g) == 1.0
    far = disk(cx=10, cy=10, r=5)
    assert iou(far, g) == 0.0 and dice(far, g) == 0.0
    assert iou(np.zeros_like(g), np.zeros_like(g)) == 0.0


def test_dice_iou_relation():
    g, p = disk(), disk(cx=44)
    i, d = iou(p, g), dice(p, g)
    assert abs(d - 2 * i / (1 + i)) < 1e-9


def test_center_click_is_deepest_point():
    x, y = center_click(disk(cx=40, cy=30))
    assert abs(x - 40) <= 1 and abs(y - 30) <= 1


def test_jitter_click_distance():
    rng = np.random.default_rng(0)
    p0 = np.array([40.0, 30.0])
    for frac in (0.1, 0.25, 0.5):
        p = jitter_click(p0, 12, frac, rng, 60, 80)
        assert abs(np.linalg.norm(p - p0) - frac * 12) < 1e-6
    assert np.all(jitter_click(p0, 12, 0, rng, 60, 80) == p0)


def test_jitter_box_moves_each_edge_by_frac_r():
    b0 = circle_box(40, 30, 12, 60, 80)
    b = jitter_box(b0, 12, 0.25, np.random.default_rng(1), 60, 80)
    assert np.allclose(np.abs(b - b0), 3.0)


def test_error_click_targets_missing_region():
    g = disk()
    pred = g & (np.mgrid[0:60, 0:80][1] < 40)       # left half only -> right half missing
    x, y, lab = error_click(pred, g)
    assert lab == 1 and x > 40 and g[int(y), int(x)]
    x, y, lab = error_click(g | disk(cx=70, cy=30, r=6), g, only_fp=True)
    assert lab == 0 and x > 55


def test_grabcut_seeded_never_empty_on_clean_apple():
    g = disk(r=10)
    img = np.full((60, 80, 3), (40, 140, 40), np.uint8)          # green leaves
    img[g] = (40, 40, 200)                                        # red apple (BGR)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    m = grabcut_box(img, circle_box(40, 30, 10, 60, 80), 10, seed_fg=0.5)
    assert m.any() and iou(m, g) > 0.8
