import numpy as np, cv2

def _dt(mask):  # distance transform, treating the image border as boundary
    return cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]

def center_click(gt):
    y, x = np.unravel_index(_dt(gt).argmax(), gt.shape)
    return np.array([x, y], float)

def jitter_click(pt, r, frac, rng, H, W):
    if frac == 0:
        return pt.copy()
    th = rng.uniform(0, 2 * np.pi)
    return np.clip(pt + frac * r * np.array([np.cos(th), np.sin(th)]), [0, 0], [W - 1, H - 1])

def circle_box(cx, cy, r, H, W):
    return np.array([max(cx - r, 0), max(cy - r, 0), min(cx + r, W - 1), min(cy + r, H - 1)], float)

def jitter_box(box, r, frac, rng, H, W):
    if frac == 0:
        return box.copy()
    b = box + frac * r * rng.choice([-1.0, 1.0], size=4)   # each edge moved by exactly frac*r
    b = np.clip(b, 0, [W - 1, H - 1, W - 1, H - 1])
    b[2], b[3] = max(b[2], b[0] + 2), max(b[3], b[1] + 2)
    return b

def error_click(pred, gt, only_fp=False):
    """Click at the centre of the largest error region -> (x, y, label) or None."""
    regions = [(pred & ~gt, 0)] if only_fp else [(gt & ~pred, 1), (pred & ~gt, 0)]
    best = None
    for err, lab in regions:
        if not err.any():
            continue
        d = _dt(err)
        if best is None or d.max() > best[0]:
            y, x = np.unravel_index(d.argmax(), d.shape)
            best = (d.max(), float(x), float(y), lab)
    return None if best is None else best[1:]