# orchard-sam-prompt-study

**Evaluating Human Prompt Efficiency and Robustness in SAM-Based Apple Instance Segmentation for Orchard Environments**
ABE 6165 — Applied Machine Vision and Deep Learning for Agricultural Systems (University of Florida) · Satyabrata Das

How little human guidance can the Segment Anything Model (SAM) receive while still producing reliable
per-apple masks in real orchard imagery? This is an inference-only evaluation (no fine-tuning) of
**SAM ViT-B** and **SAM 2.1 hiera-b+** on **5,293 apples** from the ACFR Orchard Fruit Dataset, compared
against a GrabCut baseline that uses the same box.

## Key findings

1. **Click + 1 background click is the most reliable low-effort prompt.** With SAM it reaches IoU 0.744
   at the exact prompt and 0.686 when the prompt is moved by half the apple radius. That is the best
   mean IoU at every error level.
2. **Boxes are best when they are exact, but they collapse when placed carelessly.** SAM box IoU falls
   from 0.733 to 0.420 at 50 % error, and the failure rate (IoU < 0.5) rises from 14 % to 63 %. Click
   prompts lose only 6–8 % at the same error. At 50 % error, click + 1 bg beats the box by
   **+0.267 IoU** (95 % CI 0.260–0.274) and wins on 87 % of apples.
3. **More background clicks don't help.** One background click adds +0.022 IoU over a single click
   (p < 1e-100). A second adds nothing, and a third makes the result slightly worse.
4. **SAM 2.1 is a modest upgrade for clicks, not for boxes.**
   - It is better with click prompts (+0.012 to +0.022 IoU for a single click) and reaches 85 % IoU
     within 20 clicks for **88.8 %** of apples, against 82.0 % for SAM.
   - It is *worse* with jittered boxes (−0.035 IoU at 25 % error).
5. **Occlusion is the hardest case.**
   - Occluded apples: SAM box IoU 0.540, click + 1 bg 0.651, SAM 2 click + 1 bg 0.668.
   - Clean apples: 0.83–0.86.
   - Touching neighbours cost less, and so do shadows or unclear edges in the small hand-tagged sample.
6. **SAM clearly beats GrabCut.** Seeded GrabCut reaches 0.639 IoU with an exact box (SAM box +0.094) and
   0.333 at 50 % error. Plain rect-init GrabCut returns an empty mask for 57 % of these small apples
   (IoU 0.260).
7. **Corrections are cheap.** Reaching 85 % IoU takes a median of 2 clicks. With SAM, 35 % of apples get
   there with the very first click.
8. **Real prompts are noisy, and picking the wrong apple is the main human error.** In a 50-apple
   self-timing pilot:
   - A click took 0.92 s (median) and a box 1.50 s.
   - Human placement error was about 50 % of the radius, the top of the simulated range.
   - On 15 of 50 apples both prompts went to a neighbouring apple.

![IoU vs prompt error](results/figures/fig1_iou_vs_prompt_error.png)

## Experimental design

| Condition | Prompt |
|---|---|
| A. Single click | 1 foreground point at the distance-transform maximum of the GT mask |
| B. Click + background | A + 1–3 background points, each at the centre of the largest region the mask spilled past the apple |
| C. Bounding box | Tight box from the circle annotation |
| Baseline | GrabCut (OpenCV 4.13) with the same box as C. The crop is upscaled 4×, and a centre ellipse covering 50 % of the box is seeded as sure-foreground |
| Stretch | SAM 2.1 hiera-b+ with prompts A–C |

- **Prompt error:** the click, or each box edge, is moved by exactly 0 / 10 / 25 / 50 % of the apple
  radius in a random direction. Each non-zero level uses 3 seeds, and every method sees the same draws.
- **Correction effort:** starting from the A click, each new click goes to the centre of the largest
  error region (foreground or background), for up to 20 clicks. We report clicks to 85 % IoU.
- **Metrics:** IoU, Dice, boundary F-score (2 px tolerance), the % of apples with IoU ≥ 0.85 and the %
  with IoU < 0.50.
- **Statistics:** paired bootstrap 95 % CIs and Wilcoxon signed-rank tests on per-apple IoU.
- **Ground truth:** for each apple, the ACFR fruit segmentation is clipped to that apple's annotated
  circle (overlaps go to the nearest circle).
  - Of 5,765 apples, 472 are excluded because their mask has fewer than 30 px or fills less than 15 %
    of its circle.
  - Apples are flagged *touching*, *occluded* (fills less than 60 % of its circle) or *edge-cut*.
  - 65 apples were hand-tagged as *shadowed* / *unclear boundary* (`data/annotations/hand_tags.csv`).

## Results

All numbers are over 5,293 apples. Full tables are in [`results/tables/`](results/tables/).

### Mean IoU vs prompt error (Table 2)

| Condition | 0 % | 10 % | 25 % | 50 % | Relative drop 0→50 % |
|---|---|---|---|---|---|
| SAM box | 0.733 | 0.732 | 0.712 | 0.420 | 43 % |
| SAM single click | 0.721 | 0.720 | 0.714 | 0.668 | 7 % |
| **SAM click + 1 bg** | **0.744** | **0.744** | **0.737** | **0.686** | 8 % |
| SAM click + 2 bg | 0.743 | 0.742 | 0.735 | 0.687 | 8 % |
| SAM click + 3 bg | 0.733 | 0.732 | 0.726 | 0.680 | 7 % |
| SAM 2 box | 0.726 | 0.725 | 0.677 | 0.396 | 45 % |
| SAM 2 single click | 0.733 | 0.732 | 0.729 | 0.690 | 6 % |
| **SAM 2 click + 1 bg** | **0.747** | **0.746** | **0.743** | **0.703** | 6 % |
| GrabCut box (seeded) | 0.639 | 0.607 | 0.513 | 0.333 | 48 % |
| GrabCut box (rect init, ablation) | 0.260 | 0.217 | 0.139 | 0.057 | 78 % |

At 0 % error, Dice and boundary F follow the same ranking (Table 2b). SAM click + 1 bg scores Dice 0.836
and BF 0.776. SAM box scores Dice 0.827 and BF 0.754. Seeded GrabCut scores Dice 0.755 and BF 0.583.

### Reliability (Table 6): % of apples with IoU ≥ 0.85 / IoU < 0.50

| Condition | ≥ 0.85 @ 0 % | ≥ 0.85 @ 50 % | < 0.50 @ 0 % | < 0.50 @ 50 % |
|---|---|---|---|---|
| SAM box | 36.5 | 1.0 | 14.0 | 63.1 |
| SAM click + 1 bg | 37.4 | 34.3 | 11.6 | 23.3 |
| SAM 2 box | 37.5 | 0.2 | 16.0 | 70.0 |
| SAM 2 click + 1 bg | 39.9 | 36.3 | 11.3 | 19.9 |
| GrabCut box (seeded) | 18.1 | 0.0 | 25.4 | 86.5 |

### Correction effort (Table 3)

| | SAM ViT-B | SAM 2.1 b+ |
|---|---|---|
| Reached 85 % IoU within 20 clicks | 82.0 % | 88.8 % |
| Median / mean clicks (apples that reached it) | 2 / 3.78 | 2 / 3.67 |
| Reached with 1 / ≤ 3 / ≤ 10 clicks | 34.9 / 52.4 / 75.8 % | 36.7 / 56.8 / 83.2 % |

![Correction effort](results/figures/fig2_correction_effort.png)

### Difficult cases (Table 4, IoU at 0 % → 50 % error)

| Group | Apples | SAM box | SAM click + 1 bg | SAM 2 click + 1 bg | GrabCut (seeded) |
|---|---|---|---|---|---|
| Clean | 1,049 | 0.859 → 0.519 | 0.834 → 0.820 | 0.839 → 0.837 | 0.768 → 0.418 |
| Touching | 2,869 | 0.718 → 0.417 | 0.705 → 0.650 | 0.700 → 0.658 | 0.638 → 0.334 |
| Occluded | 1,707 | 0.540 → 0.313 | 0.651 → 0.524 | 0.668 → 0.556 | 0.430 → 0.240 |
| Edge-cut | 1,094 | 0.761 → 0.361 | 0.770 → 0.715 | 0.776 → 0.738 | 0.670 → 0.291 |
| Hand-tagged: shadowed | 29 | 0.718 → 0.369 | 0.768 → 0.722 | 0.748 → 0.662 | 0.634 → 0.332 |
| Hand-tagged: unclear edge | 25 | 0.774 → 0.443 | 0.782 → 0.710 | 0.830 → 0.706 | 0.697 → 0.361 |
| Small apples (r tertile) | 1,802 | 0.701 → 0.454 | 0.724 → 0.670 | 0.732 → 0.689 | 0.594 → 0.308 |
| Large apples (r tertile) | 1,720 | 0.768 → 0.382 | 0.766 → 0.706 | 0.768 → 0.721 | 0.691 → 0.360 |

On clean, isolated apples an exact box is the best prompt (0.859). Once apples overlap, a click with a
background click is more robust.

![Difficulty groups](results/figures/fig3_difficulty_groups.png)

### Paired tests (Table 7, selected)

| Comparison | Error | Mean ΔIoU [95 % CI] | 1st better on | Wilcoxon p |
|---|---|---|---|---|
| SAM click + 1 bg − SAM box | 0 % | +0.011 [0.006, 0.016] | 59 % | 7e-29 |
| SAM click + 1 bg − SAM box | 50 % | +0.267 [0.260, 0.274] | 87 % | < 1e-300 |
| SAM click + 1 bg − SAM single click | 0 % | +0.022 [0.019, 0.026] | 66 % | 6e-134 |
| SAM box − GrabCut (seeded) | 0 % | +0.094 [0.090, 0.098] | 74 % | < 1e-300 |
| SAM 2 box − SAM box | 25 % | −0.035 [−0.037, −0.032] | 32 % | 3e-200 |
| SAM 2 single click − SAM single click | 0 % | +0.012 [0.008, 0.016] | 56 % | 4e-28 |
| SAM 2 click + 1 bg − SAM click + 1 bg | 0 % | +0.003 [−0.001, 0.007] | 59 % | 2e-29 |

At 0 % error, the mean gain of SAM 2 over SAM for click + 1 bg is not significant (its CI includes 0).
SAM 2 still wins on more apples than it loses, and the gap grows to +0.017 at 50 % error.

![SAM vs SAM 2](results/figures/fig5_sam_vs_sam2.png)

### Failure cases

![Failure gallery](results/figures/fig4_failure_gallery.png)

The cases shown are listed in `results/tables/table5_gallery_cases.csv`.

### Human-effort pilot (Table 8)

The author placed a click and then a box on 50 random apples, after 3 practice apples. Each apple was
shown with arrows marking the target. SAM ViT-B was then run on these real prompts.

| | Single click | Box |
|---|---|---|
| Time per prompt, s: median [IQR] | 0.92 [0.77–1.14] | 1.50 [1.32–1.73] |
| Time per prompt, s: mean without pauses > 30 s | 1.33 | 1.60 |
| Placement error, % of radius (median) | 53 | 46 |
| SAM IoU, all 50 apples (mean / median) | 0.484 / 0.645 | 0.449 / 0.405 |
| SAM IoU, 35 correctly targeted apples (median) | 0.797 | 0.771 |
| Click inside the apple mask | 56 % | – |

- **Cost:** a box takes about 1.6× as long as a click. Click + 1 background click (≈ 1.8 s) costs
  about the same as one box.
- **Wrong apple:** on 15 apples, both the click and the box scored IoU < 0.2 because the prompt went to
  a neighbouring apple, mostly in clusters. Leaving those out, the human prompts give IoU close to the
  simulated results.
- **No winner:** with 50 apples, the pilot can't tell the click and the box apart (the click is better
  on 48 % of apples).
- **Discarded first attempt:** the first pilot run accepted a drag as a click, so its clicks were
  invalid. It is kept as `data/annotations/timing_pilot_run1_invalid_clicks.csv` and is not used. The
  tool now rejects drags in the click step.

## Limitations

- **Ground truth:** it is derived from circle annotations clipped to the ACFR fruit segmentation, so
  boundaries of touching apples are approximate.
- **Small hand-tagged groups:** the shadowed / unclear-boundary groups have only 25–29 apples each, so
  treat those rows as indicative.
- **GrabCut seed size:** the 50 % seed was chosen on a 200-apple sample. A 30 % seed gives 0.563 IoU,
  so the baseline is somewhat sensitive to this setting.
- **Background clicks:** they are only placed on regions where the mask spilled past the apple. They
  never add missed parts of the apple; that happens only in the correction loop.
- **Simulated prompts:** the main results use simulated prompts. Human effort was measured only in a
  50-apple pilot with one annotator (the author), so treat the timings as indicative.
- **Model size:** only SAM ViT-B was evaluated, not ViT-H.

## Reproduce

### Setup

```bash
conda env create -f environment.yml      # creates env "orchard-sam" (Python 3.11, PyTorch w/ MPS/CUDA)
conda activate orchard-sam
pip install -e . --no-deps               # makes src/orchard_sam importable
python scripts/check_env.py              # verify imports + compute device

bash scripts/download_checkpoints.sh vit_b sam2   # SAM ViT-B + SAM 2.1 checkpoints
bash scripts/download_data.sh                     # ACFR dataset -> data/raw/
```

`environment.lock.yml` pins the exact versions that were tested (PyTorch, OpenCV 4.13). On Colab or
Kaggle, run `pip install -r requirements.txt`.

### Pipeline

```bash
python scripts/build_gt.py                # per-apple GT masks + apples_meta.csv (difficulty flags, splits)
python scripts/tag_apples.py              # optional: hand-tag shadowed / unclear-boundary apples
python scripts/run_experiments.py         # SAM ViT-B sweep + correction loop -> results/raw/vit_b_*.csv
python scripts/run_experiments.py --model sam2 \
       --ckpt checkpoints/sam2.1_hiera_base_plus.pt                  # SAM 2.1 -> results/raw/sam2_*.csv
python scripts/run_grabcut.py             # seeded GrabCut (CPU, multi-process)
python scripts/run_grabcut.py --seed_fg 0 --out results/raw/grabcut_x4_results.csv   # rect-init ablation
python scripts/analyze.py                 # tables 2–8 + figures 1–3, 5
python scripts/gallery.py                 # figure 4 + table 5
pytest tests/                             # unit tests
```

- **Run times:**
  - SAM ViT-B ran on a Kaggle GPU (`notebooks/01-kaggle-sam-vit-b-full-run.ipynb`). A local MPS re-run
    gave the same results (mean |ΔIoU| 0.0004).
  - SAM 2.1 took about 62 min on an Apple-silicon GPU (MPS).
  - GrabCut took about 35 min on the CPU (multi-process).
- **Human-effort pilot:** `python scripts/timing_pilot.py` (interactive), then
  `python scripts/timing_pilot.py --eval`. `analyze.py` adds Table 8 once 20 or more apples are timed.

## Layout

```
configs/            experiment settings (prompt conditions, error levels, seeds, GrabCut, GT thresholds)
data/raw/           ACFR dataset                     (git-ignored)
data/processed/     per-apple GT masks               (git-ignored)
data/annotations/   apples_meta.csv, hand_tags.csv   (tracked)
checkpoints/        SAM / SAM 2 weights              (git-ignored)
src/orchard_sam/    prompts.py, metrics.py, baselines.py (GrabCut)
scripts/            GT building, experiments, analysis, figures, tagging, timing pilot
notebooks/          Kaggle notebook for the SAM ViT-B full run
results/            figures/, tables/ (tracked); raw/, logs/ (git-ignored)
reports/            IEEE report (report/main.tex, LaTeX) and presentation
tests/              unit tests (pytest)
```

## References

- Kirillov et al., *Segment Anything*, ICCV 2023 — https://github.com/facebookresearch/segment-anything
- Ravi et al., *SAM 2: Segment Anything in Images and Videos*, 2024 — https://github.com/facebookresearch/sam2
- Bargoti & Underwood, *Deep Fruit Detection in Orchards*, ICRA 2017 (ACFR Orchard Fruit Dataset)
- Rother et al., *GrabCut*, SIGGRAPH 2004
