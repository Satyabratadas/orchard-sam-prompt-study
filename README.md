# orchard-sam-prompt-study

**Evaluating Human Prompt Efficiency and Robustness in SAM-Based Apple Instance Segmentation for Orchard Environments**
ABE 6165 — Computer Vision · Satyabrata Das

How little human guidance can the Segment Anything Model (SAM) receive while still producing reliable
per-apple masks in real orchard imagery? This project is an inference-only evaluation (no fine-tuning) covering:

| Condition | Prompt |
|---|---|
| A. Single click | 1 foreground point at the distance-transform maximum |
| B. Clicks + background | A + 1–3 background points at the largest error region |
| C. Bounding box | Tight box from the circle annotation |
| Baseline | GrabCut (OpenCV) with the same box as C |
| Stretch | SAM 2 with the same prompts |

The main experiment shifts prompt locations by 0 / 10 / 25 / 50 % of the apple radius. Masks are scored with
IoU, Dice, boundary F-score and clicks-to-85 %-IoU. Results are reported overall, per difficult-case group
(touching, occluded, shadowed, unclear boundary) and by apple size.

**Data:** ACFR Orchard Fruit Dataset (apples, 1,120 images, 308×202). The fallback dataset is MinneApple.

## Setup

```bash
conda env create -f environment.yml      # creates env "orchard-sam" (Python 3.11, PyTorch w/ MPS/CUDA)
conda activate orchard-sam
pip install -e . --no-deps               # makes src/orchard_sam importable
python scripts/check_env.py              # verify imports + compute device

bash scripts/download_checkpoints.sh     # SAM ViT-B + ViT-H  (add "sam2" for SAM 2.1)
bash scripts/download_data.sh            # ACFR dataset -> data/raw/
```

`environment.lock.yml` pins the exact versions that were tested. On Colab or Kaggle, run `pip install -r requirements.txt`.
In Jupyter, select the kernel **Python (orchard-sam)**.

## Layout

```
configs/            experiment settings (prompt conditions, error levels, seeds, metrics)
data/raw/           downloaded datasets              (git-ignored)
data/processed/     per-apple GT masks, caches       (git-ignored)
data/annotations/   hand-tagged shadow / unclear-boundary labels (tracked)
checkpoints/        SAM / SAM 2 weights              (git-ignored)
src/orchard_sam/    library code (data, prompts, models, metrics, viz)
scripts/            download + experiment entry points
notebooks/          exploration and figures
results/            figures/, tables/, logs/
reports/            final report & presentation
tests/              unit tests (pytest)
```

## Timeline

| Dates | Milestone |
|---|---|
| Nov 6–12 | Data, per-apple GT, difficult-case tags, SAM on a sample |
| Nov 13–19 | Prompt-error experiments; conditions A/B/C + GrabCut |
| Nov 20–24 | Difficult-case breakdown; SAM 2 + timing pilot (optional) |
| Nov 25–Dec 1 | Failure analysis, report, presentation |

## References

- Kirillov et al., *Segment Anything*, ICCV 2023 — https://github.com/facebookresearch/segment-anything
- Ravi et al., *SAM 2: Segment Anything in Images and Videos*, 2024 — https://github.com/facebookresearch/sam2
- Bargoti & Underwood, *Deep Fruit Detection in Orchards*, ICRA 2017 (ACFR Orchard Fruit Dataset)
- Häni et al., *MinneApple*, IEEE RA-L 2020
- Rother et al., *GrabCut*, SIGGRAPH 2004
