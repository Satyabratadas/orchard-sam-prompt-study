"""Prompt-error sweep + correction-effort loop for SAM (v1) or SAM 2.1, one row per apple x condition.

  python scripts/run_experiments.py                                   # SAM ViT-B  -> results/raw/vit_b_*.csv
  python scripts/run_experiments.py --model sam2 \
      --ckpt checkpoints/sam2.1_hiera_base_plus.pt                    # SAM 2.1 b+ -> results/raw/sam2_*.csv
GrabCut is run separately (CPU, multi-process) by scripts/run_grabcut.py.
"""
import argparse, os, sys, time, zlib
import numpy as np, cv2, pandas as pd, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from orchard_sam.metrics import all_metrics, iou
from orchard_sam.prompts import center_click, jitter_click, circle_box, jitter_box, error_click
from orchard_sam.baselines import grabcut_box

ap = argparse.ArgumentParser()
ap.add_argument('--root', default='data/raw/acfr-fruit-dataset/apples')
ap.add_argument('--gt', default='data/processed/gt')
ap.add_argument('--meta', default='data/annotations/apples_meta.csv')
ap.add_argument('--ckpt', default='checkpoints/sam_vit_b_01ec64.pth')
ap.add_argument('--model', default='vit_b', help='vit_b | vit_l | vit_h | sam2')
ap.add_argument('--sam2_cfg', default='configs/sam2.1/sam2.1_hiera_b+.yaml')
ap.add_argument('--out', default='results/raw')
ap.add_argument('--limit', type=int, default=0, help='number of images, 0 = all')
ap.add_argument('--split', default='all', help='all | train | val | test')
ap.add_argument('--seeds', type=int, default=3)
ap.add_argument('--max_clicks', type=int, default=20)
ap.add_argument('--grabcut', action='store_true', help='also run GrabCut inline (slow; prefer run_grabcut.py)')
ap.add_argument('--no_grabcut', action='store_true', help='kept for backward compatibility (GrabCut is off by default)')
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
ERRS = [0.0, 0.10, 0.25, 0.50]

dev = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
if args.model == 'sam2':
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    pred = SAM2ImagePredictor(build_sam2(args.sam2_cfg, args.ckpt, device=dev))
else:
    from segment_anything import sam_model_registry, SamPredictor
    pred = SamPredictor(sam_model_registry[args.model](checkpoint=args.ckpt).to(dev))


def predict(**kw):
    m, s, lg = pred.predict(**kw)
    return m > 0.5 if m.dtype != bool else m, s, lg   # SAM 2 returns float {0,1} masks


def sam_pts(pts, labs, mask_input=None, multi=False):
    m, s, lg = predict(point_coords=np.array(pts, float), point_labels=np.array(labs),
                       mask_input=mask_input, multimask_output=multi)
    k = int(s.argmax())
    return m[k], lg[k][None]


meta = pd.read_csv(args.meta)
meta = meta[meta.valid]
if args.split != 'all':
    meta = meta[meta.split == args.split]
images = meta.image.unique()
if args.limit:
    images = images[:args.limit]
tag = args.model if args.split == 'all' else f'{args.model}_{args.split}'
METHOD = 'sam2' if args.model == 'sam2' else 'sam'
rows, noc = [], []
t0 = time.time()

def save():
    pd.DataFrame(rows).to_csv(f'{args.out}/{tag}_results.csv', index=False)
    pd.DataFrame(noc).to_csv(f'{args.out}/{tag}_clicks.csv', index=False)

for ii, name in enumerate(images):
    bgr = cv2.imread(f'{args.root}/images/{name}.png')
    inst = np.load(f'{args.gt}/{name}.npz')['inst']
    H, W = inst.shape
    pred.set_image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))  # once per image
    crc = zlib.crc32(name.encode())
    for _, a in meta[meta.image == name].iterrows():
        gt = inst == a.apple
        base = dict(image=name, apple=int(a.apple))
        c0, b0 = center_click(gt), circle_box(a.cx, a.cy, a.r, H, W)

        # --- prompt-error sweep: A (click), B (click + bg), C (box), GrabCut (same box)
        for e in ERRS:
            for sd in range(1 if e == 0 else args.seeds):
                rng = np.random.default_rng([crc, int(a.apple), int(e * 100), sd])
                c = jitter_click(c0, a.r, e, rng, H, W)
                b = jitter_box(b0, a.r, e, rng, H, W)
                key = dict(**base, err=e, seed=sd)

                m, lg = sam_pts([c], [1], multi=True)
                rows.append(dict(**key, method=METHOD, prompt='click', n_clicks=1, **all_metrics(m, gt)))

                pts, labs = [c], [1]
                for k in range(1, 4):
                    ec = error_click(m, gt, only_fp=True)
                    if ec is not None:
                        pts.append(ec[:2]); labs.append(0)
                        m, lg = sam_pts(pts, labs, mask_input=lg)
                    rows.append(dict(**key, method=METHOD, prompt=f'click+{k}bg', n_clicks=1 + k,
                                     **all_metrics(m, gt)))

                mb, _, _ = predict(box=b, multimask_output=False)
                rows.append(dict(**key, method=METHOD, prompt='box', n_clicks=2, **all_metrics(mb[0], gt)))
                if args.grabcut:
                    rows.append(dict(**key, method='grabcut', prompt='box', n_clicks=2,
                                     **all_metrics(grabcut_box(bgr, b, a.r), gt)))

        # --- correction effort: clicks at the largest error region until max_clicks
        pts, labs = [c0], [1]
        m, lg = sam_pts(pts, labs, multi=True)
        noc.append(dict(**base, n_clicks=1, iou=iou(m, gt)))
        for k in range(2, args.max_clicks + 1):
            ec = error_click(m, gt)
            if ec is not None:
                pts.append(ec[:2]); labs.append(ec[2])
                m, lg = sam_pts(pts, labs, mask_input=lg)
            noc.append(dict(**base, n_clicks=k, iou=iou(m, gt)))

    if (ii + 1) % 20 == 0 or ii + 1 == len(images):
        save()
        print(f'{ii + 1}/{len(images)} images | {time.time() - t0:.0f}s', flush=True)

save()
r = pd.DataFrame(rows)
print('device:', dev, '| apples:', r.groupby(['image', 'apple']).ngroups)
print(r.groupby(['method', 'prompt', 'err']).iou.mean().unstack().round(3))
n = pd.DataFrame(noc)
hit = n[n.iou >= 0.85].groupby(['image', 'apple']).n_clicks.min()
tot = n.groupby(['image', 'apple']).ngroups
print(f'clicks to 85% IoU: mean {hit.mean():.2f} | reached by {len(hit)}/{tot} apples')