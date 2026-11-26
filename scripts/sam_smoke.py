import os, numpy as np, cv2, pandas as pd, torch
from segment_anything import sam_model_registry, SamPredictor

ROOT = 'data/raw/acfr-fruit-dataset/apples'
GT, META, FIG = 'data/processed/gt', 'data/annotations/apples_meta.csv', 'results/figures/sam_smoke'
os.makedirs(FIG, exist_ok=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
sam = sam_model_registry['vit_b'](checkpoint='checkpoints/sam_vit_b_01ec64.pth').to(dev)
pred = SamPredictor(sam)

def iou(a, b):
    u = np.logical_or(a, b).sum()
    return np.logical_and(a, b).sum() / u if u else 0.0

df = pd.read_csv(META)
df = df[(df.split == 'test') & df.valid]
imgs = df.image.unique()[:5]
res = []
for name in imgs:
    img = cv2.cvtColor(cv2.imread(f'{ROOT}/images/{name}.png'), cv2.COLOR_BGR2RGB)
    inst = np.load(f'{GT}/{name}.npz')['inst']
    H, W = inst.shape
    pred.set_image(img)  # slow part: once per image
    vis = img.copy()
    for _, a in df[df.image == name].iterrows():
        gt = inst == a.apple
        # A: single click at the interior point farthest from the boundary
        dt = cv2.distanceTransform(gt.astype(np.uint8), cv2.DIST_L2, 5)
        y, x = np.unravel_index(dt.argmax(), dt.shape)
        m, s, _ = pred.predict(point_coords=np.array([[x, y]]), point_labels=np.array([1]),
                               multimask_output=True)
        mA = m[s.argmax()]  # choose by SAM's own score, not GT
        # C: tight box from the circle annotation
        box = np.array([max(a.cx - a.r, 0), max(a.cy - a.r, 0),
                        min(a.cx + a.r, W - 1), min(a.cy + a.r, H - 1)])
        m, _, _ = pred.predict(box=box, multimask_output=False)
        mC = m[0]
        res.append(dict(image=name, apple=a.apple, iou_click=iou(mA, gt), iou_box=iou(mC, gt)))
        vis[mC] = (0.5 * vis[mC] + [0, 0, 127]).astype(np.uint8)
        cv2.circle(vis, (int(x), int(y)), 2, (255, 255, 0), -1)
        cv2.rectangle(vis, tuple(box[:2].astype(int)), tuple(box[2:].astype(int)), (0, 255, 0), 1)
    cv2.imwrite(f'{FIG}/{name}.png', cv2.cvtColor(np.hstack([img, vis]), cv2.COLOR_RGB2BGR))

r = pd.DataFrame(res)
print('device:', dev, '| apples:', len(r))
print(r[['iou_click', 'iou_box']].describe().round(3))

r.to_csv('results/tables/sam_smoke_per_apple.csv', index=False)
r[['iou_click', 'iou_box']].describe().round(3).to_csv('results/tables/sam_smoke_summary.csv')
print('saved to results/tables/')