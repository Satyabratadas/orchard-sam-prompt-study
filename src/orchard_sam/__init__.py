"""orchard_sam — prompt-efficiency and prompt-robustness study of SAM on orchard apples.

Planned modules:
    data.py        ACFR loading, per-apple GT (fruit mask ∩ circle, connected components)
    prompts.py     click / click+bg / box prompt simulation and location jitter
    models.py      SAM, SAM 2 and GrabCut wrappers with a common predict() interface
    metrics.py     IoU, Dice, boundary F-score, clicks-to-85%-IoU
    difficulty.py  touching / occluded detection + hand-tag loading
    viz.py         curves and failure-case gallery
"""

__version__ = "0.1.0"
