import glob, os
import numpy as np, cv2, pandas as pd

ROOT = 'data/raw/acfr-fruit-dataset/apples'
OUT, META, FIG = 'data/processed/gt', 'data/annotations/apples_meta.csv', 'results/figures/gt_check'
for d in (OUT, os.path.dirname(META), FIG): os.makedirs(d, exist_ok=True)
OCC_THR, MIN_AREA, MIN_FILL = 0.6, 30, 0.15

def split_of():
    s = {}
    for sp in ('train', 'val', 'test'):
        for l in open(f'{ROOT}/sets/{sp}.txt'):
            if l.strip(): s[l.strip()] = sp
    return s

def load_circles(p):
    out = []
    for l in open(p):
        if l.startswith('#') or not l.strip(): continue
        a = l.strip().split(',')
        out.append((int(a[0]), float(a[1]), float(a[2]), float(a[3])))
    return out

splits = split_of()
names = sorted(os.path.basename(p)[:-4] for p in glob.glob(ROOT + '/images/*.png'))
rows = []
for name in names:
    seg = cv2.imread(f'{ROOT}/segmentations/{name}_L.png')
    H, W = seg.shape[:2]
    fruit = seg[:, :, 2] > 0
    circles = load_circles(f'{ROOT}/annotations/{name}.csv')
    inst = np.zeros((H, W), np.uint16)
    if circles:
        yy, xx = np.mgrid[0:H, 0:W]
        d = np.stack([np.hypot(xx - cx, yy - cy) / r for _, cx, cy, r in circles])
        owner = np.where(fruit & (d.min(0) <= 1.0), d.argmin(0) + 1, 0)
        _, fcc = cv2.connectedComponents(fruit.astype(np.uint8), connectivity=8)
        for i, (aid, cx, cy, r) in enumerate(circles):
            m = (owner == i + 1).astype(np.uint8)
            n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            m = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])) if n > 1 else m.astype(bool)
            inst[m] = i + 1
            area, circ_area = int(m.sum()), int((d[i] <= 1.0).sum())
            fill = area / max(circ_area, 1)
            comps = np.unique(fcc[m]); comps = comps[comps > 0]
            others = set(np.unique(owner[np.isin(fcc, comps)])) - {0, i + 1} if len(comps) else set()
            rows.append(dict(image=name, apple=i + 1, cx=cx, cy=cy, r=r, gt_area=area,
                             circle_area=circ_area, fill=round(fill, 3),
                             touching=len(others) > 0, occluded=fill < OCC_THR,
                             edge=(cx - r < 0) or (cy - r < 0) or (cx + r > W - 1) or (cy + r > H - 1),
                             valid=(area >= MIN_AREA) and (fill >= MIN_FILL),
                             split=splits.get(name, 'none')))
    np.savez_compressed(f'{OUT}/{name}.npz', inst=inst)

df = pd.DataFrame(rows); df.to_csv(META, index=False)
print('apples:', len(df), '| valid:', df.valid.sum(), '| touching:', df.touching.sum(),
      '| occluded:', df.occluded.sum(), '| edge:', df.edge.sum())
print(df.fill.describe().round(3)); print(df.split.value_counts())

# visual check: 6 busiest images
rng = np.random.default_rng(0)
for name in df.groupby('image').size().sort_values().index[-6:]:
    img = cv2.imread(f'{ROOT}/images/{name}.png')
    inst = np.load(f'{OUT}/{name}.npz')['inst']
    col = rng.integers(60, 255, (inst.max() + 1, 3)); col[0] = 0
    over = np.where(inst[..., None] > 0, (0.5 * img + 0.5 * col[inst]).astype(np.uint8), img)
    for _, a in df[df.image == name].iterrows():
        c = (0, 0, 255) if a.touching else (0, 255, 255) if a.occluded else (0, 255, 0)
        cv2.circle(over, (int(a.cx), int(a.cy)), int(a.r), c, 1)
    cv2.imwrite(f'{FIG}/{name}.png', np.hstack([img, over]))
print('overlays saved to', FIG)