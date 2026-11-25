import argparse, os, sys, time, zlib
import numpy as np, cv2, pandas as pd, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from orchard_sam.metrics import all_metrics, iou
from orchard_sam.prompts import center_click, jitter_click, circle_box, jitter_box, error_click
from segment_anything import sam_model_registry, SamPredictor

ap = argparse.ArgumentParser()
ap.add_argument('--root', default='data/raw/acfr-fruit-dataset/apples')
ap.add_argument('--gt', default='data/processed/gt')
ap.add_argument('--meta', default='data/annotations/apples_meta.csv')
ap.add_argument('--ckpt', default='checkpoints/sam_vit_b_01ec64.pth')
ap.add_argument('--model', default='vit_b')
ap.add_argument('--out', default='results/raw')
ap.add_argument('--limit', type=int, default=0, help='number of images, 0 = all')
ap.add_argument('--seeds', type=int, default=3)
ap.add_argument('--max_clicks', type=int, default=20)
ap.add_argument('--no_grabcut', action='store_true')
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
ERRS = [0.0, 0.10, 0.25, 0.50]

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
pred = SamPredictor(sam_model_registry[args.model](checkpoint=args.ckpt).to(dev))

def sam_pts(pts, labs, mask_input=None, multi=False):
    m, s, lg = pred.predict(point_coords=np.array(pts, float), point_labels=np.array(labs),
                            mask_input=mask_input, multimask_output=multi)
    k = int(s.argmax())
    return m[k], lg[k][None]

def grabcut(bgr, box, r):
    """GrabCut from the same box SAM gets, run at SAM's input scale.

    SAM resizes every image so its long side is 1024 px (~3.3x for ACFR's 308x202
    frames). At native scale the apples are only ~30-40 px wide and GrabCut's
    smoothness term wins: it labels the whole box background (IoU 0). Upscaling
    the crop by the same factor SAM uses keeps the comparison fair.
    """
    H, W = bgr.shape[:2]
    s = max(1.0, 1024 / max(H, W))  # SAM's ResizeLongestSide factor
    pad = int(2 * r)  # crop around the box for speed
    X0, Y0 = max(int(box[0]) - pad, 0), max(int(box[1]) - pad, 0)
    X1, Y1 = min(int(np.ceil(box[2])) + pad, W), min(int(np.ceil(box[3])) + pad, H)
    crop = bgr[Y0:Y1, X0:X1]
    big = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    bx0, by0 = int(round((box[0] - X0) * s)), int(round((box[1] - Y0) * s))
    bx1 = min(int(round((box[2] - X0) * s)), big.shape[1] - 1)
    by1 = min(int(round((box[3] - Y0) * s)), big.shape[0] - 1)
    rect = (bx0, by0, max(bx1 - bx0, 1), max(by1 - by0, 1))
    mask = np.zeros(big.shape[:2], np.uint8)
    out = np.zeros((H, W), bool)
    try:
        cv2.setRNGSeed(0)
        cv2.grabCut(big, mask, rect, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return out
    fg = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.float32)
    fg = cv2.resize(fg, (X1 - X0, Y1 - Y0), interpolation=cv2.INTER_AREA)
    out[Y0:Y1, X0:X1] = fg >= 0.5
    return out

meta = pd.read_csv(args.meta)
meta = meta[meta.valid]
images = meta.image.unique()
if args.limit:
    images = images[:args.limit]
tag = args.model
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
                rows.append(dict(**key, method='sam', prompt='click', n_clicks=1, **all_metrics(m, gt)))

                pts, labs = [c], [1]
                for k in range(1, 4):
                    ec = error_click(m, gt, only_fp=True)
                    if ec is not None:
                        pts.append(ec[:2]); labs.append(0)
                        m, lg = sam_pts(pts, labs, mask_input=lg)
                    rows.append(dict(**key, method='sam', prompt=f'click+{k}bg', n_clicks=1 + k,
                                     **all_metrics(m, gt)))

                mb, _, _ = pred.predict(box=b, multimask_output=False)
                rows.append(dict(**key, method='sam', prompt='box', n_clicks=2, **all_metrics(mb[0], gt)))
                if not args.no_grabcut:
                    rows.append(dict(**key, method='grabcut', prompt='box', n_clicks=2,
                                     **all_metrics(grabcut(bgr, b, a.r), gt)))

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