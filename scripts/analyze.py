"""Turn the raw result CSVs into the report's tables and figures.

Inputs : results/raw/vit_b_results.csv, results/raw/vit_b_clicks.csv,
         results/raw/grabcut_x4_results.csv, data/annotations/apples_meta.csv,
         data/annotations/hand_tags.csv (optional)
Outputs: results/tables/*.csv + *.md, results/figures/fig*.png
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAW, TAB, FIG = "results/raw", "results/tables", "results/figures"
META, TAGS = "data/annotations/apples_meta.csv", "data/annotations/hand_tags.csv"
os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)

# ---- style: validated palette (blue / orange / aqua), neutral grey for the classical baseline
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
STYLE = {
    "sam:box":       dict(label="SAM box",              color="#257de0", marker="s", ls="-"),
    "sam:click":     dict(label="SAM single click",     color="#f47230", marker="o", ls="-"),
    "sam:click+1bg": dict(label="SAM click + 1 bg",     color="#00b894", marker="^", ls="-"),
    "grabcut:box":   dict(label="GrabCut box (4× up)",  color="#8a8a8a", marker="D", ls="--"),
}
LABELS = {**{k: v["label"] for k, v in STYLE.items()},
          "sam:click+2bg": "SAM click + 2 bg", "sam:click+3bg": "SAM click + 3 bg"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100})


def md_table(df, path, floatfmt="{:.3f}"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    open(path, "w").write("\n".join(lines) + "\n")


# ---------------------------------------------------------------- load
sam = pd.read_csv(f"{RAW}/vit_b_results.csv")
gc = pd.read_csv(f"{RAW}/grabcut_x4_results.csv"); gc["method"] = "grabcut"
clicks = pd.read_csv(f"{RAW}/vit_b_clicks.csv")
meta = pd.read_csv(META)
meta = meta[meta.valid].copy()
res = pd.concat([sam, gc], ignore_index=True)
res["cond"] = res.method + ":" + res.prompt

# average over seeds within each apple first, so every apple counts once
pa = res.groupby(["cond", "err", "image", "apple"], as_index=False)[["iou", "dice", "bf"]].mean()

# ---------------------------------------------------------------- Table 2: main results
main = pa.groupby(["cond", "err"]).agg(n_apples=("iou", "size"), iou=("iou", "mean"), iou_sd=("iou", "std"),
                                       dice=("dice", "mean"), bf=("bf", "mean")).reset_index()
main["iou_ci95"] = 1.96 * main.iou_sd / np.sqrt(main.n_apples)
main["condition"] = main.cond.map(LABELS)
main.to_csv(f"{TAB}/table2_main_results_long.csv", index=False)
order = ["sam:box", "sam:click", "sam:click+1bg", "sam:click+2bg", "sam:click+3bg", "grabcut:box"]
wide = main.pivot(index="cond", columns="err", values="iou").reindex(order)
wide.columns = [f"IoU @ {int(c * 100)}%" for c in wide.columns]
wide["drop 0→50% (rel.)"] = 1 - wide.iloc[:, -1] / wide.iloc[:, 0]
wide.insert(0, "Condition", [LABELS[c] for c in wide.index])
wide.to_csv(f"{TAB}/table2_iou_by_error.csv", index=False)
md_table(wide, f"{TAB}/table2_iou_by_error.md")
other = main[main.err == 0].set_index("cond").reindex(order)[["condition", "n_apples", "iou", "iou_ci95", "dice", "bf"]]
other.columns = ["Condition", "Apples", "IoU", "IoU ±95% CI", "Dice", "Boundary F"]
other.to_csv(f"{TAB}/table2b_metrics_at_0pct.csv", index=False)
md_table(other, f"{TAB}/table2b_metrics_at_0pct.md")

# ---------------------------------------------------------------- Table 3: correction effort
noc = clicks[clicks.iou >= 0.85].groupby(["image", "apple"]).n_clicks.min()
n_all = clicks.groupby(["image", "apple"]).ngroups
kmax = int(clicks.n_clicks.max())
reach = pd.DataFrame({"clicks": range(1, kmax + 1),
                      "pct_reached_85": [100 * (noc <= k).sum() / n_all for k in range(1, kmax + 1)]})
curve = clicks.groupby("n_clicks").iou.agg(["mean", "std", "size"]).reset_index()
curve["ci95"] = 1.96 * curve["std"] / np.sqrt(curve["size"])
t3 = pd.DataFrame({"Metric": ["Apples", "Reached 85% IoU within 20 clicks", "Mean clicks to 85% (reached only)",
                              "Median clicks to 85% (reached only)", "Reached with 1 click", "Reached within 3 clicks",
                              "Reached within 5 clicks", "Reached within 10 clicks"],
                   "Value": [f"{n_all}", f"{len(noc)} ({100 * len(noc) / n_all:.1f}%)", f"{noc.mean():.2f}",
                             f"{noc.median():.0f}"] + [f"{100 * (noc <= k).sum() / n_all:.1f}%" for k in (1, 3, 5, 10)]})
t3.to_csv(f"{TAB}/table3_correction_effort.csv", index=False)
md_table(t3, f"{TAB}/table3_correction_effort.md")
curve.to_csv(f"{TAB}/table3b_iou_vs_clicks.csv", index=False)

# ---------------------------------------------------------------- Table 4: difficult cases & size
meta["size"] = pd.qcut(meta.r, 3, labels=["Small", "Medium", "Large"])
tags = pd.read_csv(TAGS) if os.path.exists(TAGS) else None
if tags is not None:
    meta = meta.merge(tags, on=["image", "apple"], how="left")
groups = {
    "All apples": meta.index == meta.index,
    "Clean (not touching/occluded/edge)": ~meta.touching & ~meta.occluded & ~meta.edge,
    "Touching": meta.touching, "Occluded": meta.occluded, "Edge-cut": meta.edge,
}
if tags is not None:
    groups["Hand-tagged: neither"] = (meta.shadowed == 0) & (meta.unclear == 0)
    groups["Hand-tagged: shadowed"] = meta.shadowed == 1
    groups["Hand-tagged: unclear edge"] = meta.unclear == 1
for s in ["Small", "Medium", "Large"]:
    groups[f"Size: {s} (r tertile)"] = meta["size"] == s
rows = []
for g, mask in groups.items():
    keys = meta.loc[mask.fillna(False) if hasattr(mask, "fillna") else mask, ["image", "apple"]]
    sub = pa.merge(keys, on=["image", "apple"])
    row = {"Group": g, "Apples": len(keys)}
    for c in ["sam:box", "sam:click", "sam:click+1bg", "grabcut:box"]:
        for e in (0.0, 0.5):
            v = sub[(sub.cond == c) & (sub.err == e)].iou
            row[f"{LABELS[c]} @{int(e * 100)}%"] = v.mean() if len(v) else np.nan
    rows.append(row)
t4 = pd.DataFrame(rows)
t4.to_csv(f"{TAB}/table4_difficulty_groups.csv", index=False)
md_table(t4, f"{TAB}/table4_difficulty_groups.md")

# ---------------------------------------------------------------- Figure 1: IoU vs prompt error
fig, ax = plt.subplots(figsize=(7, 4.3))
x = sorted(main.err.unique())
for c, st in STYLE.items():
    d = main[main.cond == c].sort_values("err")
    xs = d.err * 100
    ax.fill_between(xs, d.iou - d.iou_ci95, d.iou + d.iou_ci95, color=st["color"], alpha=0.15, lw=0)
    ax.plot(xs, d.iou, color=st["color"], marker=st["marker"], ls=st["ls"], lw=2, ms=8,
            mec="white", mew=1.5, label=st["label"])
# end-of-line value labels, nudged apart so close values don't overlap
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
ax.set_title("Segmentation quality vs. prompt error", loc="left", fontsize=12, color=INK)
ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=9)
fig.tight_layout(); fig.savefig(f"{FIG}/fig1_iou_vs_prompt_error.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- Figure 2: correction effort (two panels, one axis each)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.8))
a1.fill_between(curve.n_clicks, curve["mean"] - curve.ci95, curve["mean"] + curve.ci95, color="#257de0", alpha=0.15, lw=0)
a1.plot(curve.n_clicks, curve["mean"], color="#257de0", lw=2, marker="o", ms=5, mec="white", mew=1)
a1.axhline(0.85, color=INK2, lw=1, ls=":"); a1.text(kmax, 0.86, "85% target", ha="right", va="bottom", fontsize=9, color=INK2)
a1.set_ylim(0.5, 1); a1.set_xlabel("Number of clicks"); a1.set_ylabel("Mean IoU")
a1.set_title("Quality vs. number of clicks", loc="left", fontsize=11)
a2.plot(reach.clicks, reach.pct_reached_85, color="#257de0", lw=2, drawstyle="steps-post")
summary = "\n".join(f"{k} click{'s' if k > 1 else ''}: {reach.loc[reach.clicks == k, 'pct_reached_85'].iloc[0]:.0f}%"
                    for k in (1, 3, 5, 10))
a2.text(0.97, 0.05, summary, transform=a2.transAxes, ha="right", va="bottom", fontsize=9, color=INK, linespacing=1.5)
a2.set_ylim(0, 100); a2.set_xlabel("Number of clicks"); a2.set_ylabel("% of apples at ≥85% IoU")
a2.set_title("Apples reaching 85% IoU", loc="left", fontsize=11)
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

# ---------------------------------------------------------------- console summary
print("\nTable 2 - IoU by prompt error\n", wide.round(3).to_string(index=False))
print("\nTable 3 - correction effort\n", t3.to_string(index=False))
print("\nTable 4 - groups (IoU)\n", t4.round(3).to_string(index=False))
print(f"\nSaved tables to {TAB}/ and figures to {FIG}/")