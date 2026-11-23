"""Hand-tag a random sample of apples as shadowed and/or unclear-boundary.

Keys: n = neither, s = shadowed, u = unclear edge, b = both, q = quit (progress is saved).
Output: data/annotations/hand_tags.csv  (re-running continues where you left off)
"""
import os
import numpy as np
import cv2
import pandas as pd

ROOT, GT = 'data/raw/acfr-fruit-dataset/apples', 'data/processed/gt'
META, OUT = 'data/annotations/apples_meta.csv', 'data/annotations/hand_tags.csv'
N = 150
KEYS = {ord('n'): (0, 0), ord('s'): (1, 0), ord('u'): (0, 1), ord('b'): (1, 1)}

meta = pd.read_csv(META)
sample = meta[meta.valid].sample(n=N, random_state=42).reset_index(drop=True)
rows = pd.read_csv(OUT).to_dict('records') if os.path.exists(OUT) else []
seen = {(r['image'], int(r['apple'])) for r in rows}
todo = [a for _, a in sample.iterrows() if (a.image, int(a.apple)) not in seen]
print(f'{len(rows)} already tagged, {len(todo)} to go')

for a in todo:
    img = cv2.imread(f'{ROOT}/images/{a.image}.png')
    inst = np.load(f'{GT}/{a.image}.npz')['inst']
    H, W = inst.shape
    m = int(a.r * 2.2) + 4
    x0, y0 = max(int(a.cx) - m, 0), max(int(a.cy) - m, 0)
    x1, y1 = min(int(a.cx) + m, W), min(int(a.cy) + m, H)
    crop = img[y0:y1, x0:x1]
    s = 420 / max(crop.shape[:2])
    big = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    mk = cv2.resize((inst[y0:y1, x0:x1] == a.apple).astype(np.uint8), (big.shape[1], big.shape[0]),
                    interpolation=cv2.INTER_NEAREST)
    over = big.copy()
    cnts, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(over, cnts, -1, (0, 255, 255), 2)
    view = np.hstack([big, np.zeros((big.shape[0], 8, 3), np.uint8), over])
    bar = np.zeros((60, max(view.shape[1], 760), 3), np.uint8)
    view = np.hstack([view, np.zeros((view.shape[0], bar.shape[1] - view.shape[1], 3), np.uint8)])
    cv2.putText(bar, f'{len(rows) + 1}/{N}   n=neither  s=shadowed  u=unclear edge  b=both  q=quit',
                (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imshow('tag apples', np.vstack([bar, view]))
    k = 0
    while k not in KEYS and k != ord('q'):
        k = cv2.waitKey(0) & 0xFF
    if k == ord('q'):
        break
    sh, un = KEYS[k]
    rows.append(dict(image=a.image, apple=int(a.apple), shadowed=sh, unclear=un))
    pd.DataFrame(rows).to_csv(OUT, index=False)   # saved after every key press

cv2.destroyAllWindows()
cv2.waitKey(1)
df = pd.DataFrame(rows)
if len(df):
    print(f'tagged {len(df)} | shadowed {int(df.shadowed.sum())} | unclear {int(df.unclear.sum())}')