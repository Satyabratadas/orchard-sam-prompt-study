"""Failure-case gallery: re-runs SAM (CPU is fine) on 8 selected apples, chosen from the result CSVs,
and draws image + ground-truth outline + predicted mask + the prompt used.

Cases: box collapses under 50% error (x2) | single click fails where a box works (x2)
       one background click fixes a leak (x2) | never reaches 85% IoU in 20 clicks (x1)
       GrabCut fails where SAM succeeds (x1)
Output: results/figures/fig4_failure_gallery.png + results/tables/table5_gallery_cases.csv
"""
import os, sys, zlib
import numpy as np, cv2, pandas as pd, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from orchard_sam.prompts import center_click, jitter_click, circle_box, jitter_box, error_click
from orchard_sam.metrics import iou
from segment_anything import sam_model_registry, SamPredictor

ROOT, GT = "data/raw/acfr-fruit-dataset/apples", "data/processed/gt"
META, RAW, FIG, TAB = "data/annotations/apples_meta.csv", "results/raw", "results/figures", "results/tables"
CKPT = "checkpoints/sam_vit_b_01ec64.pth"
PRED_C, GT_C, POS_C, NEG_C, BOX_C = "#257de0", "#ffd400", "#ff4fa3", "#00e0ff", "#ffffff"

key = ["image", "apple"]
res = pd.read_csv(f"{RAW}/vit_b_results.csv"); res["cond"] = res.method + ":" + res.prompt
gc = pd.read_csv(f"{RAW}/grabcut_x4_results.csv")
clk = pd.read_csv(f"{RAW}/vit_b_clicks.csv")
meta = pd.read_csv(META).set_index(key)


def sel(cond, err, seed=0, df=res):
    d = df[(df.err == err) & (df.seed == seed)]
    if "cond" in d: d = d[d.cond == cond]
    return d.set_index(key).iou


box0, box50, click0, bg0 = sel("sam:box", 0.0), sel("sam:box", 0.5), sel("sam:click", 0.0), sel("sam:click+1bg", 0.0)
gc0 = sel(None, 0.0, df=gc)
last = clk[clk.n_clicks == clk.n_clicks.max()].set_index(key).iou

cases, used_imgs = [], set()


def pick(series, kind, n):
    for k in series.index:
        if n == 0: break
        if k[0] in used_imgs: continue
        cases.append((k, kind)); used_imgs.add(k[0]); n -= 1


pick((box0 - box50)[box0 > 0.85].sort_values(ascending=False), "box50", 2)
pick(click0[box0 > 0.80].sort_values(), "click0", 2)
pick((bg0 - click0).sort_values(ascending=False), "bgfix", 2)
pick(last.sort_values(), "never", 1)
pick(box0[gc0.reindex(box0.index) == 0].sort_values(ascending=False), "gc", 1)

# ---------------------------------------------------------------- models
dev = "cuda" if torch.cuda.is_available() else "cpu"
pred = SamPredictor(sam_model_registry["vit_b"](checkpoint=CKPT).to(dev))


def sam_pts(pts, labs, mask_input=None, multi=False):
    m, s, lg = pred.predict(point_coords=np.array(pts, float), point_labels=np.array(labs),
                            mask_input=mask_input, multimask_output=multi)
    k = int(s.argmax()); return m[k], lg[k][None]


def grabcut_x4(bgr, box, r, scale=4):
    H, W = bgr.shape[:2]; pad = int(2 * r)
    X0, Y0 = max(int(box[0]) - pad, 0), max(int(box[1]) - pad, 0)
    X1, Y1 = min(int(np.ceil(box[2])) + pad, W), min(int(np.ceil(box[3])) + pad, H)
    crop = cv2.resize(np.ascontiguousarray(bgr[Y0:Y1, X0:X1]), None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    rect = (int((box[0] - X0) * scale), int((box[1] - Y0) * scale),
            max(int((box[2] - box[0]) * scale), 1), max(int((box[3] - box[1]) * scale), 1))
    m = np.zeros(crop.shape[:2], np.uint8); out = np.zeros((H, W), bool)
    try:
        cv2.setRNGSeed(0); cv2.grabCut(crop, m, rect, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return out
    fg = cv2.resize(((m == 1) | (m == 3)).astype(np.uint8), (X1 - X0, Y1 - Y0), interpolation=cv2.INTER_NEAREST)
    out[Y0:Y1, X0:X1] = fg > 0
    return out


# ---------------------------------------------------------------- run each case
panels, rows = [], []
for (name, apple), kind in cases:
    a = meta.loc[(name, apple)]
    bgr = cv2.imread(f"{ROOT}/images/{name}.png"); rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    gt = np.load(f"{GT}/{name}.npz")["inst"] == apple
    H, W = gt.shape
    pred.set_image(rgb)
    c0, b0 = center_click(gt), circle_box(a.cx, a.cy, a.r, H, W)
    pts, labs, boxes = [], [], []
    if kind == "box50":
        rng = np.random.default_rng([zlib.crc32(name.encode()), int(apple), 50, 0])
        jitter_click(c0, a.r, 0.5, rng, H, W); b = jitter_box(b0, a.r, 0.5, rng, H, W)
        m = pred.predict(box=b, multimask_output=False)[0][0]
        boxes = [(b0, "tight box", ":"), (b, "box shifted 50%", "-")]
        title = f"Box, 50% error\nIoU {iou(m, gt):.2f}  (accurate box {box0[(name, apple)]:.2f})"
    elif kind == "click0":
        m, _ = sam_pts([c0], [1], multi=True); pts, labs = [c0], [1]
        title = f"Single click fails\nIoU {iou(m, gt):.2f}  (box gets {box0[(name, apple)]:.2f})"
    elif kind == "bgfix":
        m1, lg = sam_pts([c0], [1], multi=True); pts, labs = [c0], [1]; m = m1
        ec = error_click(m1, gt, only_fp=True)
        if ec is not None:
            pts.append(ec[:2]); labs.append(0); m, _ = sam_pts(pts, labs, mask_input=lg)
        title = f"1 background click fixes a leak\nIoU {iou(m1, gt):.2f} → {iou(m, gt):.2f}"
    elif kind == "never":
        pts, labs = [c0], [1]; m, lg = sam_pts(pts, labs, multi=True)
        for _ in range(int(clk.n_clicks.max()) - 1):
            ec = error_click(m, gt)
            if ec is None: break
            pts.append(ec[:2]); labs.append(ec[2]); m, lg = sam_pts(pts, labs, mask_input=lg)
        title = f"Still below 85% after {len(pts)} clicks\nIoU {iou(m, gt):.2f}"
    else:  # gc
        m = grabcut_x4(bgr, b0, a.r)
        boxes = [(b0, "box", "-")]
        title = f"GrabCut fails, SAM box works\nGrabCut IoU {iou(m, gt):.2f} | SAM {box0[(name, apple)]:.2f}"
    panels.append((rgb, gt, m, a, pts, labs, boxes, title))
    rows.append(dict(image=name, apple=apple, case=kind, iou_recomputed=round(float(iou(m, gt)), 3),
                     touching=a.touching, occluded=a.occluded, edge=a.edge, radius=round(a.r, 1)))
    print(f"{kind:7s} {name} apple {apple}: IoU {iou(m, gt):.3f}")

# ---------------------------------------------------------------- draw
fig, axes = plt.subplots(2, 4, figsize=(13, 7.2))
for ax, (rgb, gt, m, a, pts, labs, boxes, title) in zip(axes.flat, panels):
    H, W = gt.shape; mg = 2.6 * a.r
    x0, x1 = int(max(a.cx - mg, 0)), int(min(a.cx + mg, W)); y0, y1 = int(max(a.cy - mg, 0)), int(min(a.cy + mg, H))
    ax.imshow(rgb[y0:y1, x0:x1], interpolation="bicubic", extent=(x0 - .5, x1 - .5, y1 - .5, y0 - .5))
    ov = np.zeros((*m.shape, 4)); ov[m] = (*matplotlib.colors.to_rgb(PRED_C), 0.45)
    ax.imshow(ov[y0:y1, x0:x1], interpolation="nearest", extent=(x0 - .5, x1 - .5, y1 - .5, y0 - .5))
    yy, xx = np.mgrid[y0:y1, x0:x1]
    ax.contour(xx, yy, gt[y0:y1, x0:x1].astype(float), levels=[0.5], colors=GT_C, linewidths=1.6)
    for b, lab, ls in boxes:
        ax.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=BOX_C, ls=ls, lw=1.6))
    for (x, y), l in zip(pts, labs):
        ax.plot(x, y, marker="o" if l else "X", ms=9, mfc=POS_C if l else NEG_C, mec="black", mew=1)
    ax.set_xlim(x0 - .5, x1 - .5); ax.set_ylim(y1 - .5, y0 - .5)
    ax.set_title(title, fontsize=9.5, loc="left"); ax.set_xticks([]); ax.set_yticks([])
for ax in axes.flat[len(panels):]:
    ax.axis("off")
handles = [plt.Line2D([], [], color=GT_C, lw=2, label="ground truth"),
           plt.Rectangle((0, 0), 1, 1, fc=PRED_C, alpha=0.45, label="predicted mask"),
           plt.Line2D([], [], ls="", marker="o", mfc=POS_C, mec="black", ms=8, label="foreground click"),
           plt.Line2D([], [], ls="", marker="X", mfc=NEG_C, mec="black", ms=8, label="background click"),
           plt.Line2D([], [], color="black", lw=1.5, label="box (dotted = tight, solid = used)")]
fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=9)
fig.suptitle("Failure cases (SAM ViT-B; GrabCut with 4× upscaling)", x=0.01, ha="left", fontsize=12)
fig.tight_layout(rect=(0, 0.05, 1, 0.96))
os.makedirs(FIG, exist_ok=True)
fig.savefig(f"{FIG}/fig4_failure_gallery.png", dpi=200)
pd.DataFrame(rows).to_csv(f"{TAB}/table5_gallery_cases.csv", index=False)
print(f"saved {FIG}/fig4_failure_gallery.png")