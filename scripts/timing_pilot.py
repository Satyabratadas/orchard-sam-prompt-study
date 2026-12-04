"""Human-effort pilot (not a user study): time yourself placing a click and a box on ~50 apples.

  python scripts/timing_pilot.py            # collect   -> data/annotations/timing_pilot.csv  (resumable)
  python scripts/timing_pilot.py --eval     # score SAM on YOUR prompts -> results/raw/pilot_sam.csv

For every apple the target is the apple in the centre of the view: four yellow arrows point at
it from the frame edges and stop just short of it (its exact size is not shown). If two apples
touch, the target is the one where the arrows' lines would cross. Two timed tasks per apple:
  1. CLICK  - click once in the MIDDLE of the apple (a drag here is rejected: click again)
  2. BOX    - press, drag and release to draw a box around the whole apple (your click is shown as a dot)
Keys:  r = redo this apple   u = undo the previous apple   s = skip   q = save & quit
(progress is saved after every apple)
The first 3 apples are practice and are excluded from the analysis.
"""
import argparse, os, sys, time
import numpy as np, pandas as pd, cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
ROOT, GT = 'data/raw/acfr-fruit-dataset/apples', 'data/processed/gt'
META = 'data/annotations/apples_meta.csv'
N, N_PRACTICE = 53, 3
COLS = ['image', 'apple', 'r', 'practice', 'click_x', 'click_y', 'click_s', 'box_x0', 'box_y0', 'box_x1', 'box_y1', 'box_s']

ap = argparse.ArgumentParser()
ap.add_argument('--eval', action='store_true')
ap.add_argument('--out', default='data/annotations/timing_pilot.csv')
ap.add_argument('--ckpt', default='checkpoints/sam_vit_b_01ec64.pth')
args = ap.parse_args()
OUT = args.out

meta = pd.read_csv(META)
sample = meta[meta.valid].sample(n=N, random_state=7).reset_index(drop=True)


# ---------------------------------------------------------------------------------- collect
def collect():
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    rows = pd.read_csv(OUT).to_dict('records') if os.path.exists(OUT) else []
    done = {(r['image'], int(r['apple'])) for r in rows}
    todo = [(i, a) for i, a in sample.iterrows() if (a.image, int(a.apple)) not in done]
    print(f'{len(rows)} done, {len(todo)} to go')
    if not todo:
        return
    plt.rcParams['toolbar'] = 'None'
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    fig.subplots_adjust(0.02, 0.02, 0.98, 0.92)
    st = dict(k=0, mode='click', t0=0.0, press=None, rect=None, rec={}, quit=False, warn='')

    def show():
        i, a = todo[st['k']]
        img = cv2.cvtColor(cv2.imread(f"{ROOT}/images/{a.image}.png"), cv2.COLOR_BGR2RGB)
        H, W = img.shape[:2]
        half = max(4 * a.r, 45)
        x0, x1, y0, y1 = a.cx - half, a.cx + half, a.cy - half, a.cy + half
        ax.clear()
        ax.imshow(img, interpolation='bicubic')
        ax.set_xlim(x0, x1); ax.set_ylim(y1, y0); ax.set_xticks([]); ax.set_yticks([])
        ax.set_facecolor('black')
        # four yellow arrows from the frame edges stop 1.8 r from the target centre: they localise the
        # apple (also when it touches a neighbour) without revealing its exact extent
        t = half - 1.8 * a.r
        kw = dict(arrowprops=dict(arrowstyle='-|>', color='yellow', lw=2.5, mutation_scale=22), annotation_clip=False)
        for (xs, ys), (xe, ye) in [((a.cx, y0), (a.cx, y0 + t)), ((a.cx, y1), (a.cx, y1 - t)),
                                   ((x0, a.cy), (x0 + t, a.cy)), ((x1, a.cy), (x1 - t, a.cy))]:
            ax.annotate('', xy=(xe, ye), xytext=(xs, ys), **kw)
        if st['mode'] == 'box':                 # show the click that was just recorded
            ax.plot(st['rec']['click_x'], st['rec']['click_y'], 'o', ms=7, mfc='cyan', mec='black')
        prog = f"PRACTICE {i + 1}/{N_PRACTICE}" if i < N_PRACTICE else f"Apple {i + 1 - N_PRACTICE}/{N - N_PRACTICE}"
        task = 'CLICK once in the MIDDLE of the apple the arrows point at' if st['mode'] == 'click' \
            else 'Now DRAG a BOX around that whole apple'
        ax.set_title(f"{prog}   {task}{st['warn']}\n(r = redo this apple, u = undo previous, s = skip, q = save & quit)",
                     fontsize=11, loc='left', color='red' if st['warn'] else 'black')
        st['warn'] = ''
        st['rect'] = None
        fig.canvas.draw(); fig.canvas.flush_events()
        st['t0'] = time.perf_counter()

    def finish_apple(skipped=False):
        i, a = todo[st['k']]
        if not skipped:
            rows.append(dict(image=a.image, apple=int(a.apple), r=a.r, practice=i < N_PRACTICE, **st['rec']))
            pd.DataFrame(rows).to_csv(OUT, index=False)
        st['k'] += 1; st['mode'] = 'click'; st['rec'] = {}
        if st['k'] >= len(todo):
            plt.close(fig)
        else:
            show()

    def on_press(e):
        if e.inaxes is not ax or e.xdata is None:
            return
        st['press'] = (e.xdata, e.ydata, time.perf_counter())

    def on_move(e):
        if st['mode'] != 'box' or st['press'] is None or e.xdata is None:
            return
        x, y, _ = st['press']
        if st['rect'] is None:
            st['rect'] = ax.add_patch(Rectangle((x, y), 0, 0, fill=False, ec='yellow', lw=1.5))
        st['rect'].set_bounds(min(x, e.xdata), min(y, e.ydata), abs(e.xdata - x), abs(e.ydata - y))
        fig.canvas.draw_idle()

    def on_release(e):
        if st['press'] is None:
            return
        x, y, tp = st['press']; st['press'] = None
        xe, ye = (e.xdata, e.ydata) if e.xdata is not None else (x, y)
        if st['mode'] == 'click':               # a click must be a click, not the start of a box
            if abs(xe - x) >= 2 or abs(ye - y) >= 2:
                if st['rect'] is not None:
                    st['rect'].remove(); st['rect'] = None
                st['warn'] = '   <- that was a drag, just CLICK'; t0 = st['t0']; show(); st['t0'] = t0
                return
            st['rec'].update(click_x=x, click_y=y, click_s=tp - st['t0'])
            st['mode'] = 'box'; show()
            return
        if abs(xe - x) < 2 or abs(ye - y) < 2:      # a click, not a drag: try again
            if st['rect'] is not None:
                st['rect'].remove(); st['rect'] = None; fig.canvas.draw_idle()
            return
        st['rec'].update(box_x0=min(x, xe), box_y0=min(y, ye), box_x1=max(x, xe), box_y1=max(y, ye),
                         box_s=time.perf_counter() - st['t0'])
        finish_apple()

    def on_key(e):
        if e.key == 'q':
            plt.close(fig)
        elif e.key == 's':
            finish_apple(skipped=True)
        elif e.key == 'r':                      # mis-click: start this apple again
            st['mode'] = 'click'; st['rec'] = {}; st['press'] = None; show()
        elif e.key == 'u' and rows:             # discard the last saved apple and redo it next
            last = rows.pop(); pd.DataFrame(rows, columns=COLS).to_csv(OUT, index=False)
            j = sample[(sample.image == last['image']) & (sample.apple == last['apple'])].index[0]
            todo.insert(st['k'], (j, sample.loc[j]))
            st['mode'] = 'click'; st['rec'] = {}; st['press'] = None
            print(f"undid {last['image']} apple {last['apple']}"); show()

    for ev, fn in [('button_press_event', on_press), ('motion_notify_event', on_move),
                   ('button_release_event', on_release), ('key_press_event', on_key)]:
        fig.canvas.mpl_connect(ev, fn)
    show()
    plt.show()
    real = sum(not r['practice'] for r in rows)
    print(f'saved {len(rows)} apples to {OUT}  ({real}/{N - N_PRACTICE} timed apples done'
          + (', re-run to continue)' if real < N - N_PRACTICE else ')'))


# ---------------------------------------------------------------------------------- evaluate
def evaluate():
    import torch
    from orchard_sam.metrics import all_metrics
    from orchard_sam.prompts import center_click, circle_box
    from segment_anything import sam_model_registry, SamPredictor
    d = pd.read_csv(OUT)
    d = d[~d.practice.astype(bool)]
    if d.empty:
        if os.path.exists('results/raw/pilot_sam.csv'):
            os.remove('results/raw/pilot_sam.csv')          # never leave a stale score file behind
        sys.exit(f'No timed apples in {OUT} yet (only the {N_PRACTICE} practice apples). '
                 f'Run  python scripts/timing_pilot.py  again to continue collecting.')
    print(f'scoring SAM on {len(d)} timed apples')
    dev = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    pred = SamPredictor(sam_model_registry['vit_b'](checkpoint=args.ckpt).to(dev))
    rows = []
    for _, a in d.iterrows():
        bgr = cv2.imread(f'{ROOT}/images/{a.image}.png')
        gt = np.load(f'{GT}/{a.image}.npz')['inst'] == a.apple
        H, W = gt.shape
        m0 = meta[(meta.image == a.image) & (meta.apple == a.apple)].iloc[0]
        pred.set_image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        c = np.array([a.click_x, a.click_y])
        b = np.array([a.box_x0, a.box_y0, a.box_x1, a.box_y1])
        tight = circle_box(m0.cx, m0.cy, m0.r, H, W)
        mc, sc, _ = pred.predict(point_coords=c[None], point_labels=np.array([1]), multimask_output=True)
        mb, _, _ = pred.predict(box=b, multimask_output=False)
        rows.append(dict(image=a.image, apple=int(a.apple), r=a.r, click_s=a.click_s, box_s=a.box_s,
                         click_err=np.linalg.norm(c - center_click(gt)) / a.r,      # vs the simulated click
                         box_err=np.abs(b - tight).mean() / a.r,                     # mean edge offset vs tight box
                         click_in_gt=bool(gt[int(np.clip(round(c[1]), 0, H - 1)), int(np.clip(round(c[0]), 0, W - 1))]),
                         **{f'click_{k}': v for k, v in all_metrics(mc[int(sc.argmax())], gt).items()},
                         **{f'box_{k}': v for k, v in all_metrics(mb[0], gt).items()}))
    r = pd.DataFrame(rows)
    os.makedirs('results/raw', exist_ok=True)
    r.to_csv('results/raw/pilot_sam.csv', index=False)
    print(r.describe().T[['mean', '50%', 'std']].round(3))


evaluate() if args.eval else collect()
