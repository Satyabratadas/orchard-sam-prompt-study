"""Turn the raw result CSVs into the report's tables and figures.

Inputs (results/raw/):
    vit_b_results.csv, vit_b_clicks.csv      SAM ViT-B prompt sweep + correction loop   (required)
    grabcut_seed_results.csv                 GrabCut, centre-seeded box (main baseline) (required)
    grabcut_x4_results.csv                   GrabCut, plain rect init (ablation)        (optional)
    sam2_results.csv, sam2_clicks.csv        SAM 2.1 hiera-b+ (stretch goal)            (optional)
    pilot_sam.csv                            timing pilot scored with SAM               (optional)
  + data/annotations/apples_meta.csv, data/annotations/hand_tags.csv (optional)
Outputs: results/tables/table*.csv + *.md, results/figures/fig*.png
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAW, TAB, FIG = "results/raw", "results/tables", "results/figures"
META, TAGS = "data/annotations/apples_meta.csv", "data/annotations/hand_tags.csv"
os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)
ex = lambda f: os.path.exists(f"{RAW}/{f}")

# ---- style: validated palette (blue / orange / aqua), neutral grey for the classical baseline
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
STYLE = {
    "sam:box":       dict(label="SAM box",                  color=BLUE,   marker="s", ls="-"),
    "sam:click":     dict(label="SAM single click",         color=ORANGE, marker="o", ls="-"),
    "sam:click+1bg": dict(label="SAM click + 1 bg",         color=AQUA,   marker="^", ls="-"),
    "grabcut:box":   dict(label="GrabCut box (seeded)",     color=GREY,   marker="D", ls="--"),
}
LABELS = {**{k: v["label"] for k, v in STYLE.items()},
          "sam:click+2bg": "SAM click + 2 bg", "sam:click+3bg": "SAM click + 3 bg",
          "grabcut_rect:box": "GrabCut box (rect init)",
          "sam2:box": "SAM 2 box", "sam2:click": "SAM 2 single click", "sam2:click+1bg": "SAM 2 click + 1 bg",
          "sam2:click+2bg": "SAM 2 click + 2 bg", "sam2:click+3bg": "SAM 2 click + 3 bg"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100})


def md_table(df, path, floatfmt="{:.3f}"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) and not np.isnan(v)
                                       else ("–" if isinstance(v, float) else str(v)) for v in r) + " |")
    open(path, "w").write("\n".join(lines) + "\n")


def save(df, name, **kw):
    df.to_csv(f"{TAB}/{name}.csv", index=False); md_table(df, f"{TAB}/{name}.md", **kw)


# ---------------------------------------------------------------- load
key = ["image", "apple"]
parts = [pd.read_csv(f"{RAW}/vit_b_results.csv")]
gcs = pd.read_csv(f"{RAW}/grabcut_seed_results.csv"); gcs["method"] = "grabcut"; parts.append(gcs)
if ex("grabcut_x4_results.csv"):
    g = pd.read_csv(f"{RAW}/grabcut_x4_results.csv"); g["method"] = "grabcut_rect"; parts.append(g)
HAS_SAM2 = ex("sam2_results.csv") and ex("sam2_clicks.csv")
if HAS_SAM2:
    s2 = pd.read_csv(f"{RAW}/sam2_results.csv")
    HAS_SAM2 = s2.groupby(key).ngroups == parts[0].groupby(key).ngroups   # only use a finished run
    if HAS_SAM2: parts.append(s2)
    else: print("SAM 2 run incomplete - skipped")
res = pd.concat(parts, ignore_index=True)
res["cond"] = res.method + ":" + res.prompt
clicks = {"SAM ViT-B": pd.read_csv(f"{RAW}/vit_b_clicks.csv")}
if HAS_SAM2: clicks["SAM 2.1 b+"] = pd.read_csv(f"{RAW}/sam2_clicks.csv")
meta = pd.read_csv(META)
meta = meta[meta.valid].copy()

# average over seeds within each apple first, so every apple counts once
pa = res.groupby(["cond", "err", "image", "apple"], as_index=False)[["iou", "dice", "bf"]].mean()
ERRS = sorted(pa.err.unique())
order = ["sam:box", "sam:click", "sam:click+1bg", "sam:click+2bg", "sam:click+3bg"]
order += [c for c in ["sam2:box", "sam2:click", "sam2:click+1bg", "sam2:click+2bg", "sam2:click+3bg"] if HAS_SAM2]
order += ["grabcut:box"] + (["grabcut_rect:box"] if "grabcut_rect:box" in set(pa.cond) else [])

# ---------------------------------------------------------------- Table 2: main results
main = pa.groupby(["cond", "err"]).agg(n_apples=("iou", "size"), iou=("iou", "mean"), iou_sd=("iou", "std"),
                                       dice=("dice", "mean"), bf=("bf", "mean"),
                                       empty=("iou", lambda x: (x == 0).mean())).reset_index()
main["iou_ci95"] = 1.96 * main.iou_sd / np.sqrt(main.n_apples)
main["condition"] = main.cond.map(LABELS)
main.to_csv(f"{TAB}/table2_main_results_long.csv", index=False)
wide = main.pivot(index="cond", columns="err", values="iou").reindex(order)
wide.columns = [f"IoU @ {int(c * 100)}%" for c in wide.columns]
wide["drop 0→50% (rel.)"] = 1 - wide.iloc[:, -1] / wide.iloc[:, 0]
wide.insert(0, "Condition", [LABELS[c] for c in wide.index])
save(wide, "table2_iou_by_error")
other = main[main.err == 0].set_index("cond").reindex(order)[["condition", "n_apples", "iou", "iou_ci95", "dice", "bf", "empty"]]
other["empty"] = (100 * other["empty"]).map("{:.1f}%".format)
other.columns = ["Condition", "Apples", "IoU", "IoU ±95% CI", "Dice", "Boundary F", "Empty masks"]
save(other, "table2b_metrics_at_0pct")

# ---------------------------------------------------------------- Table 3: correction effort (per model)
t3, curves, reaches = {}, {}, {}
for model, ck in clicks.items():
    noc = ck[ck.iou >= 0.85].groupby(key).n_clicks.min()
    n_all = ck.groupby(key).ngroups
    kmax = int(ck.n_clicks.max())
    reaches[model] = pd.DataFrame({"clicks": range(1, kmax + 1),
                                   "pct_reached_85": [100 * (noc <= k).sum() / n_all for k in range(1, kmax + 1)]})
    c = ck.groupby("n_clicks").iou.agg(["mean", "std", "size"]).reset_index()
    c["ci95"] = 1.96 * c["std"] / np.sqrt(c["size"]); curves[model] = c
    t3[model] = [f"{n_all}", f"{len(noc)} ({100 * len(noc) / n_all:.1f}%)", f"{noc.mean():.2f}", f"{noc.median():.0f}"] + \
                [f"{100 * (noc <= k).sum() / n_all:.1f}%" for k in (1, 3, 5, 10)]
t3 = pd.DataFrame({"Metric": ["Apples", f"Reached 85% IoU within {kmax} clicks", "Mean clicks to 85% (reached only)",
                              "Median clicks to 85% (reached only)", "Reached with 1 click", "Reached within 3 clicks",
                              "Reached within 5 clicks", "Reached within 10 clicks"], **t3})
save(t3, "table3_correction_effort")
pd.concat([c.assign(model=m) for m, c in curves.items()]).to_csv(f"{TAB}/table3b_iou_vs_clicks.csv", index=False)

# ---------------------------------------------------------------- Table 4: difficult cases & size
meta["size"] = pd.qcut(meta.r, 3, labels=["Small", "Medium", "Large"])
tags = pd.read_csv(TAGS) if os.path.exists(TAGS) else None
if tags is not None:
    meta = meta.merge(tags, on=key, how="left")
groups = {
    "All apples": pd.Series(True, index=meta.index),
    "Clean (not touching/occluded/edge)": ~meta.touching & ~meta.occluded & ~meta.edge,
    "Touching": meta.touching, "Occluded": meta.occluded, "Edge-cut": meta.edge,
}
if tags is not None:
    groups["Hand-tagged: neither"] = (meta.shadowed == 0) & (meta.unclear == 0)
    groups["Hand-tagged: shadowed"] = meta.shadowed == 1
    groups["Hand-tagged: unclear edge"] = meta.unclear == 1
for s in ["Small", "Medium", "Large"]:
    groups[f"Size: {s} (r tertile)"] = meta["size"] == s
t4_conds = ["sam:box", "sam:click", "sam:click+1bg"] + (["sam2:box", "sam2:click+1bg"] if HAS_SAM2 else []) + ["grabcut:box"]
rows = []
for g, mask in groups.items():
    keys = meta.loc[mask.fillna(False).astype(bool), key]
    sub = pa.merge(keys, on=key)
    row = {"Group": g, "Apples": len(keys)}
    for c in t4_conds:
        for e in (0.0, 0.5):
            v = sub[(sub.cond == c) & (sub.err == e)].iou
            row[f"{LABELS[c]} @{int(e * 100)}%"] = v.mean() if len(v) else np.nan
    rows.append(row)
t4 = pd.DataFrame(rows)
save(t4, "table4_difficulty_groups")

# ---------------------------------------------------------------- Table 6: reliability (share of usable masks)
rel = []
for c in order:
    for e in ERRS:
        v = pa[(pa.cond == c) & (pa.err == e)].iou
        rel.append({"Condition": LABELS[c], "err": int(e * 100), "≥0.75": 100 * (v >= 0.75).mean(),
                    "≥0.85": 100 * (v >= 0.85).mean(), "<0.50 (failure)": 100 * (v < 0.5).mean()})
rel = pd.DataFrame(rel)
t6 = rel.pivot(index="Condition", columns="err", values=["≥0.85", "<0.50 (failure)"])
t6.columns = [f"% IoU {a} @{b}%" for a, b in t6.columns]
t6 = t6.reindex([LABELS[c] for c in order]).reset_index()
save(t6, "table6_reliability", floatfmt="{:.1f}")
rel.to_csv(f"{TAB}/table6b_reliability_long.csv", index=False)

# ---------------------------------------------------------------- Table 7: paired comparisons per apple
rng = np.random.default_rng(0)


def paired(a, b, e):
    x = pa[(pa.cond == a) & (pa.err == e)].set_index(key).iou
    y = pa[(pa.cond == b) & (pa.err == e)].set_index(key).iou
    d = (x - y.reindex(x.index)).dropna().values
    boot = rng.choice(d, (2000, len(d))).mean(1)
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    return dict(Comparison=f"{LABELS[a]} − {LABELS[b]}", err=f"{int(e * 100)}%", n=len(d), mean_diff=d.mean(),
                ci_lo=np.percentile(boot, 2.5), ci_hi=np.percentile(boot, 97.5),
                a_better=f"{100 * (d > 0).mean():.0f}%", p_wilcoxon=f"{p:.1e}")


pairs = [("sam:click+1bg", "sam:box"), ("sam:click", "sam:box"), ("sam:click+1bg", "sam:click"),
         ("sam:box", "grabcut:box")]
if HAS_SAM2:
    pairs += [("sam2:box", "sam:box"), ("sam2:click", "sam:click"), ("sam2:click+1bg", "sam:click+1bg")]
t7 = pd.DataFrame([paired(a, b, e) for a, b in pairs for e in (0.0, 0.25, 0.5)])
t7.columns = ["Comparison", "Prompt error", "Apples", "Mean ΔIoU", "95% CI low", "95% CI high",
              "Apples where 1st is better", "Wilcoxon p"]
save(t7, "table7_paired_tests")

# ---------------------------------------------------------------- Figure 1: IoU vs prompt error
fig, ax = plt.subplots(figsize=(7, 4.3))
x = ERRS
for c, st in STYLE.items():
    d = main[main.cond == c].sort_values("err")
    xs = d.err * 100
    ax.fill_between(xs, d.iou - d.iou_ci95, d.iou + d.iou_ci95, color=st["color"], alpha=0.15, lw=0)
    ax.plot(xs, d.iou, color=st["color"], marker=st["marker"], ls=st["ls"], lw=2, ms=8,
            mec="white", mew=1.5, label=st["label"])
ends = sorted(((main[(main.cond == c)].sort_values("err").iou.iloc[-1], c) for c in STYLE), reverse=True)
pos = []
for v, c in ends:
    y_ = v if not pos or pos[-1] - v >= 0.04 else pos[-1] - 0.04
    pos.append(y_)
    ax.annotate(f"{v:.2f}", (x[-1] * 100, v), xytext=(x[-1] * 100 + 2.5, y_), textcoords="data",
                va="center", fontsize=9, color=INK)
ax.set_xticks([e * 100 for e in x]); ax.set_xticklabels([f"{int(e * 100)}%" for e in x])
ax.set_xlim(-3, 60); ax.set_ylim(0, 1)
ax.set_xlabel("Prompt error (% of apple radius)"); ax.set_ylabel("Mean IoU (±95% CI)")
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.set_title("Segmentation quality vs. prompt error (SAM ViT-B)", loc="left", fontsize=12, color=INK)
ax.legend(frameon=False, loc="lower left", ncol=2, fontsize=9)
fig.tight_layout(); fig.savefig(f"{FIG}/fig1_iou_vs_prompt_error.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- Figure 2: correction effort (two panels, one axis each)
MSTY = {"SAM ViT-B": dict(color=BLUE, marker="o", ls="-"), "SAM 2.1 b+": dict(color=ORANGE, marker="s", ls="--")}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.8))
for model, c in curves.items():
    st = MSTY[model]
    a1.fill_between(c.n_clicks, c["mean"] - c.ci95, c["mean"] + c.ci95, color=st["color"], alpha=0.15, lw=0)
    a1.plot(c.n_clicks, c["mean"], lw=2, ms=5, mec="white", mew=1, label=model, **st)
    a2.plot(reaches[model].clicks, reaches[model].pct_reached_85, color=st["color"], ls=st["ls"], lw=2,
            drawstyle="steps-post", label=model)
a1.axhline(0.85, color=INK2, lw=1, ls=":"); a1.text(kmax, 0.84, "85% target", ha="right", va="top", fontsize=9, color=INK2)
a1.set_ylim(0.5, 1); a1.set_xlabel("Number of clicks"); a1.set_ylabel("Mean IoU")
a1.set_title("Quality vs. number of clicks", loc="left", fontsize=11)
r0 = reaches["SAM ViT-B"]
summary = "SAM ViT-B\n" + "\n".join(f"{k} click{'s' if k > 1 else ''}: {r0.loc[r0.clicks == k, 'pct_reached_85'].iloc[0]:.0f}%"
                                    for k in (1, 3, 5, 10))
a2.text(0.97, 0.05, summary, transform=a2.transAxes, ha="right", va="bottom", fontsize=9, color=INK, linespacing=1.5)
a2.set_ylim(0, 100); a2.set_xlabel("Number of clicks"); a2.set_ylabel("% of apples at ≥85% IoU")
a2.set_title("Apples reaching 85% IoU", loc="left", fontsize=11)
if len(curves) > 1:
    a1.legend(frameon=False, fontsize=9, loc="lower right")
for a in (a1, a2):
    a.grid(axis="y", color=GRID, lw=0.8); a.set_axisbelow(True); a.set_xlim(0.5, kmax + 0.5)
    a.set_xticks([1] + list(range(5, kmax + 1, 5)))
fig.tight_layout(); fig.savefig(f"{FIG}/fig2_correction_effort.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- Figure 3: difficult cases (accurate prompts)
show = [g for g in groups if g != "All apples"]
d3 = t4.set_index("Group").loc[show]
series = ["sam:box", "sam:click", "sam:click+1bg", "grabcut:box"]
fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(show) + 1.3))
h = 0.8 / len(series)
y = np.arange(len(show))
for i, c in enumerate(series):
    vals = d3[f"{LABELS[c]} @0%"].values
    ax.barh(y + (i - (len(series) - 1) / 2) * h, vals, height=h * 0.9, color=STYLE[c]["color"],
            label=STYLE[c]["label"], edgecolor="white", linewidth=1)
ax.set_yticks(y); ax.set_yticklabels([f"{g}  (n={int(d3.loc[g, 'Apples'])})" for g in show], fontsize=9)
ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xlabel("Mean IoU at 0% prompt error")
ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.set_title("Quality by difficult-case group and apple size", loc="left", fontsize=12)
ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.35, -0.15), ncol=2)
fig.tight_layout(); fig.savefig(f"{FIG}/fig3_difficulty_groups.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- Figure 5: SAM vs SAM 2 (small multiples by prompt)
if HAS_SAM2:
    prompts = [("box", "Box"), ("click", "Single click"), ("click+1bg", "Click + 1 bg")]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
    for ax, (p, title) in zip(axes, prompts):
        ends = []
        for m, model in [("sam", "SAM ViT-B"), ("sam2", "SAM 2.1 b+")]:
            d = main[main.cond == f"{m}:{p}"].sort_values("err"); st = MSTY[model]
            ax.fill_between(d.err * 100, d.iou - d.iou_ci95, d.iou + d.iou_ci95, color=st["color"], alpha=0.15, lw=0)
            ax.plot(d.err * 100, d.iou, lw=2, ms=7, mec="white", mew=1.2, label=model, **st)
            ends.append(d.iou.iloc[-1])
        hi, lo = max(ends), min(ends)            # end labels, nudged apart so they never overlap
        mid = (hi + lo) / 2
        for v in ends:
            y_ = (max(v, mid + 0.03) if v == hi else min(v, mid - 0.03))
            ax.text(54, y_, f"{v:.2f}", va="center", fontsize=8.5, color=INK)
        ax.set_title(title, loc="left", fontsize=11); ax.set_xticks([e * 100 for e in ERRS])
        ax.set_xticklabels([f"{int(e * 100)}%" for e in ERRS]); ax.set_xlim(-3, 64); ax.set_ylim(0, 1)
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True); ax.set_xlabel("Prompt error (% of radius)")
    axes[0].set_ylabel("Mean IoU (±95% CI)"); axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle("SAM vs. SAM 2 under the same prompts", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(); fig.savefig(f"{FIG}/fig5_sam_vs_sam2.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- Table 8: human-effort pilot (optional)
p = pd.read_csv(f"{RAW}/pilot_sam.csv") if ex("pilot_sam.csv") else None
if p is not None and len(p) < 20:
    print(f"Timing pilot has only {len(p)} timed apples (need >= 20) - Table 8 skipped")
    for f in ("csv", "md"):
        if os.path.exists(f"{TAB}/table8_timing_pilot.{f}"): os.remove(f"{TAB}/table8_timing_pilot.{f}")
    p = None
if p is not None:
    # the timer runs from the moment an apple is shown, so a break taken mid-pilot shows up as one very long
    # time: report the median [IQR] and a mean with pauses (> PAUSE_S) left out
    PAUSE_S = 30
    med = lambda s: f"{s.median():.2f} [{s.quantile(.25):.2f}–{s.quantile(.75):.2f}]"
    mn = lambda s: f"{s.mean():.3f} (median {s.median():.3f})"
    t8 = pd.DataFrame({"Metric": ["Apples timed", "Time per prompt, s: median [IQR]",
                                  f"Time per prompt, s: mean without pauses > {PAUSE_S} s",
                                  f"Pauses > {PAUSE_S} s excluded from that mean",
                                  "Human prompt error, % of radius: median [IQR]",
                                  "SAM IoU from the human prompt", "Click landed inside the apple"],
                       "Single click": [len(p), med(p.click_s), f"{p.click_s[p.click_s <= PAUSE_S].mean():.2f}",
                                        int((p.click_s > PAUSE_S).sum()), med(100 * p.click_err), mn(p.click_iou),
                                        f"{100 * p.click_in_gt.mean():.0f}%"],
                       "Box": [len(p), med(p.box_s), f"{p.box_s[p.box_s <= PAUSE_S].mean():.2f}",
                               int((p.box_s > PAUSE_S).sum()), med(100 * p.box_err), mn(p.box_iou), "–"]})
    save(t8, "table8_timing_pilot")
    print("\nTable 8 - timing pilot\n", t8.to_string(index=False))

# ---------------------------------------------------------------- console summary
print("\nTable 2 - IoU by prompt error\n", wide.round(3).to_string(index=False))
print("\nTable 2b - metrics at 0%\n", other.round(3).to_string(index=False))
print("\nTable 3 - correction effort\n", t3.to_string(index=False))
print("\nTable 4 - groups (IoU)\n", t4.round(3).to_string(index=False))
print("\nTable 6 - reliability\n", t6.round(1).to_string(index=False))
print("\nTable 7 - paired tests\n", t7.round(3).to_string(index=False))
print(f"\nSaved tables to {TAB}/ and figures to {FIG}/")
