"""GrabCut baseline over the same prompt-error sweep as run_experiments.py (CPU, multi-process).

  python scripts/run_grabcut.py                      # centre-seeded GrabCut -> results/raw/grabcut_seed_results.csv
  python scripts/run_grabcut.py --seed_fg 0 \
      --out results/raw/grabcut_x4_results.csv       # plain rect-init GrabCut (the 57 %-empty-mask version)
"""
import argparse, os, sys, time, zlib
from multiprocessing import Pool
import numpy as np, cv2, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from orchard_sam.metrics import all_metrics
from orchard_sam.prompts import jitter_click, circle_box, jitter_box
from orchard_sam.baselines import grabcut_box

ap = argparse.ArgumentParser()
ap.add_argument('--root', default='data/raw/acfr-fruit-dataset/apples')
ap.add_argument('--gt', default='data/processed/gt')
ap.add_argument('--meta', default='data/annotations/apples_meta.csv')
ap.add_argument('--out', default='results/raw/grabcut_seed_results.csv')
ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--seeds', type=int, default=3)
ap.add_argument('--scale', type=int, default=4)
ap.add_argument('--seed_fg', type=float, default=0.5, help='sure-FG ellipse size (fraction of box); 0 = rect init')
ap.add_argument('--workers', type=int, default=os.cpu_count())
args = ap.parse_args()
ERRS = [0.0, 0.10, 0.25, 0.50]
META = pd.read_csv(args.meta); META = META[META.valid]
METHOD = f'grabcut_seed{int(args.seed_fg * 100)}_x{args.scale}' if args.seed_fg > 0 else f'grabcut_x{args.scale}'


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
                m = grabcut_box(bgr, b, a.r, scale=args.scale, seed_fg=args.seed_fg)
                rows.append(dict(image=name, apple=int(a.apple), err=e, seed=sd, method=METHOD,
                                 prompt='box', n_clicks=2, **all_metrics(m, gt)))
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
    print('method:', METHOD, '| apples:', df.groupby(['image', 'apple']).ngroups, '| workers:', args.workers)
    print(df.groupby('err')[['iou', 'dice', 'bf']].mean().round(3))
    print('empty masks:', f'{(df.iou == 0).mean():.1%}')
