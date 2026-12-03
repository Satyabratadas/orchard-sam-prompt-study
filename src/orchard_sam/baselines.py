"""Classical GrabCut baseline, given the same box prompt as SAM.

Two initialisations are supported:

* ``seed_fg = 0``  – OpenCV's standard ``GC_INIT_WITH_RECT``: outside the box is background,
  inside is "probably foreground".  On ACFR's small apples (r ~ 15-25 px) with a box drawn
  tight around the circle this collapses to an all-background mask for most apples (57 % empty
  masks at 0 % prompt error), because the in-box colour model is fitted to almost the same
  pixels as the out-of-box model and the smoothness term then wins.
* ``seed_fg > 0``  – ``GC_INIT_WITH_MASK``: the same box, plus an ellipse of ``seed_fg`` x the box
  size at the box centre marked as *sure* foreground.  This uses only the box (no ground
  truth), so the comparison with SAM stays at equal prompt effort, and it removes the empty-mask
  failure mode.

In both cases the crop around the box is upscaled ``scale`` x before GrabCut (SAM itself works
at ~3.3x the native resolution), and the result is resized back.
"""
import numpy as np
import cv2


def grabcut_box(bgr, box, r, scale=4, seed_fg=0.5, iters=5, pad_factor=2.0):
    H, W = bgr.shape[:2]
    pad = int(pad_factor * r)
    X0, Y0 = max(int(box[0]) - pad, 0), max(int(box[1]) - pad, 0)
    X1, Y1 = min(int(np.ceil(box[2])) + pad, W), min(int(np.ceil(box[3])) + pad, H)
    crop = np.ascontiguousarray(bgr[Y0:Y1, X0:X1])
    if scale > 1:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    x0, y0 = int((box[0] - X0) * scale), int((box[1] - Y0) * scale)
    w, h = max(int((box[2] - box[0]) * scale), 1), max(int((box[3] - box[1]) * scale), 1)
    mask = np.zeros(crop.shape[:2], np.uint8)
    out = np.zeros((H, W), bool)
    bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
    try:
        cv2.setRNGSeed(0)
        if seed_fg > 0:
            mask[y0:y0 + h, x0:x0 + w] = cv2.GC_PR_FGD
            axes = (max(int(w * seed_fg / 2), 1), max(int(h * seed_fg / 2), 1))
            cv2.ellipse(mask, (x0 + w // 2, y0 + h // 2), axes, 0, 0, 360, int(cv2.GC_FGD), -1)
            cv2.grabCut(crop, mask, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
        else:
            cv2.grabCut(crop, mask, (x0, y0, w, h), bgd, fgd, iters, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return out
    fg = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8)
    if scale > 1:
        fg = cv2.resize(fg, (X1 - X0, Y1 - Y0), interpolation=cv2.INTER_NEAREST)
    out[Y0:Y1, X0:X1] = fg > 0
    return out
