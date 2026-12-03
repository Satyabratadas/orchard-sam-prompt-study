import argparse, os, sys, time, zlib
from multiprocessing import Pool
import numpy as np, cv2, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from orchard_sam.metrics import all_metrics
from orchard_sam.prompts import jitter_click, circle_box, jitter_box

ap = argparse.ArgumentParser()
ap.add_argument('--root', default='data/raw/acfr-fruit-dataset/apples')
ap.add_argument('--gt', default='data/processed/gt')
ap.add_argument('--meta', default='data/annotations/apples_meta.csv')
ap.add_argument('--out', default='results/raw/grabcut_x4_results.csv')
ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--seeds', type=int, default=3)
ap.add_argument('--scale', type=int, default=4)
ap.add_argument('--workers', type=int, default=os.cpu_count())
args = ap.parse_args()
ERRS = [0.0, 0.10, 0.25, 0.50]
META = pd.read_csv(args.meta); META = META[META.valid]

def grabcut(bgr, box, r, scale):
    H, W = bgr.shape[:2]
    pad = int(2 * r)
    X0, Y0 = max(int(box[0]) - pad, 0), max(int(box[1]) - pad, 0)
    X1, Y1 = min(int(np.ceil(box[2])) + pad, W), min(int(np.ceil(box[3])) + pad, H)
    crop = np.ascontiguousarray(bgr[Y0:Y1, X0:X1])
    if scale > 1:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    rect = (int((box[0] - X0) * scale), int((box[1] - Y0) * scale),
            max(int((box[2] - box[0]) * scale), 1), max(int((box[3] - box[1]) * scale), 1))
    mask = np.zeros(crop.shape[:2], np.uint8)
    out = np.zeros((H, W), bool)
    try:
        cv2.setRNGSeed(0)
        cv2.grabCut(crop, mask, rect, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return out
    fg = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8)
    if scale > 1:
        fg = cv2.resize(fg, (X1 - X0, Y1 - Y0), interpolation=cv2.INTER_NEAREST)
    out[Y0:Y1, X0:X1] = fg > 0
    return out

def run_image(name):
    cv2.setNumThreads(1)
    bgr = cv2.imread(f'{args.root}/images/{name}.png')
    inst = np.load(f'{args.gt}/{name}.npz')['inst']
    H, W = inst.shape
    crc = zlib.crc32(name.encode())
    rows = []
    for _, a in META[META.image == name].iterrows():
        gt = inst == a.apple
        b0 = circle_box(a.cx, a.cy, a.r, H, W)
        for e in ERRS:
            for sd in range(1 if e == 0 else args.seeds):
                rng = np.random.default_rng([crc, int(a.apple), int(e * 100), sd])
                jitter_click(np.zeros(2), a.r, e, rng, H, W)   # same draw order as run_experiments.py
                b = jitter_box(b0, a.r, e, rng, H, W)
                rows.append(dict(image=name, apple=int(a.apple), err=e, seed=sd, method=f'grabcut_x{args.scale}',
                                 prompt='box', n_clicks=2, **all_metrics(grabcut(bgr, b, a.r, args.scale), gt)))
    return rows

if __name__ == '__main__':
    images = META.image.unique()
    if args.limit: images = images[:args.limit]
    t0 = time.time(); rows = []
    with Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run_image, images, chunksize=4)):
            rows += r
            if (i + 1) % 50 == 0: print(f'{i + 1}/{len(images)} images | {time.time() - t0:.0f}s', flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df = pd.DataFrame(rows); df.to_csv(args.out, index=False)
    print('apples:', df.groupby(['image', 'apple']).ngroups, '| workers:', args.workers)
    print(df.groupby('err')[['iou', 'dice', 'bf']].mean().round(3))
    print('empty masks:', f'{(df.iou == 0).mean():.1%}')