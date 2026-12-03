import numpy as np, cv2, pandas as pd
ROOT, GT = 'data/raw/acfr-fruit-dataset/apples', 'data/processed/gt'
meta = pd.read_csv('data/annotations/apples_meta.csv').query('valid').sample(40, random_state=0)

def gc(bgr, box, r, pad_f=2.0, scale=1, iters=5):
    H, W = bgr.shape[:2]; pad = int(pad_f * r)
    X0, Y0 = max(int(box[0]) - pad, 0), max(int(box[1]) - pad, 0)
    X1, Y1 = min(int(np.ceil(box[2])) + pad, W), min(int(np.ceil(box[3])) + pad, H)
    crop = np.ascontiguousarray(bgr[Y0:Y1, X0:X1])
    if scale > 1: crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    rect = (int((box[0] - X0) * scale), int((box[1] - Y0) * scale),
            max(int((box[2] - box[0]) * scale), 1), max(int((box[3] - box[1]) * scale), 1))
    m = np.zeros(crop.shape[:2], np.uint8); cv2.setRNGSeed(0)
    try: cv2.grabCut(crop, m, rect, np.zeros((1, 65)), np.zeros((1, 65)), iters, cv2.GC_INIT_WITH_RECT)
    except cv2.error: pass
    fg = ((m == 1) | (m == 3)).astype(np.uint8)
    if scale > 1: fg = cv2.resize(fg, (X1 - X0, Y1 - Y0), interpolation=cv2.INTER_NEAREST)
    out = np.zeros((H, W), bool); out[Y0:Y1, X0:X1] = fg > 0
    return out

V = {'current (pad 2r)': {}, 'pad 1r': dict(pad_f=1.0), 'pad 0.5r': dict(pad_f=0.5),
     '4x upscale': dict(scale=4), '4x + pad 1r': dict(scale=4, pad_f=1.0),
     '1 iteration': dict(iters=1), 'full image': dict(pad_f=99)}
iou = {k: [] for k in V}; empty = {k: 0 for k in V}
for _, a in meta.iterrows():
    bgr = cv2.imread(f'{ROOT}/images/{a.image}.png')
    gt = np.load(f'{GT}/{a.image}.npz')['inst'] == a.apple
    H, W = gt.shape
    box = np.array([max(a.cx - a.r, 0), max(a.cy - a.r, 0), min(a.cx + a.r, W - 1), min(a.cy + a.r, H - 1)])
    for k, kw in V.items():
        p = gc(bgr, box, a.r, **kw); u = (p | gt).sum()
        iou[k].append((p & gt).sum() / u if u else 0); empty[k] += int(p.sum() == 0)
for k in V:
    print(f'{k:18s} mean IoU {np.mean(iou[k]):.3f} | empty masks {empty[k]}/40')