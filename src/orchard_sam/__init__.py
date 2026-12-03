"""orchard_sam — prompt-efficiency and prompt-robustness study of SAM on orchard apples.

Modules:
    prompts.py     click / click+bg / box prompt simulation, location jitter, corrective clicks
    metrics.py     IoU, Dice, boundary F-score
    baselines.py   GrabCut baseline given the same box prompt as SAM

Data preparation, experiments and figures live in scripts/ (build_gt.py, run_experiments.py,
run_grabcut.py, analyze.py, gallery.py, tag_apples.py, timing_pilot.py).
"""

__version__ = "0.2.0"
