import numpy as np, cv2

def iou(p, g):
    u = np.logical_or(p, g).sum()
    return float(np.logical_and(p, g).sum() / u) if u else 0.0

def dice(p, g):
    s = p.sum() + g.sum()
    return float(2 * np.logical_and(p, g).sum() / s) if s else 0.0

def _boundary(m):
    m = m.astype(np.uint8)
    return (m - cv2.erode(m, np.ones((3, 3), np.uint8))) > 0

def boundary_f(p, g, tol=2):
    bp, bg = _boundary(p), _boundary(g)
    if bp.sum() == 0 or bg.sum() == 0:
        return 0.0
    dg = cv2.distanceTransform((~bg).astype(np.uint8), cv2.DIST_L2, 3)
    dp = cv2.distanceTransform((~bp).astype(np.uint8), cv2.DIST_L2, 3)
    prec, rec = (dg[bp] <= tol).mean(), (dp[bg] <= tol).mean()
    return float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0

def all_metrics(p, g):
    return dict(iou=iou(p, g), dice=dice(p, g), bf=boundary_f(p, g))