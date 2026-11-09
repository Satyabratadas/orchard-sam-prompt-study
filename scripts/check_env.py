"""Sanity-check the orchard-sam environment: imports, versions and compute device."""

import importlib

PKGS = [
    "numpy", "scipy", "skimage", "sklearn", "PIL", "cv2", "pandas", "matplotlib",
    "seaborn", "statsmodels", "tqdm", "yaml", "torch", "torchvision",
    "segment_anything", "sam2", "pycocotools",
]

for name in PKGS:
    try:
        mod = importlib.import_module(name)
        print(f"  ok  {name:18s} {getattr(mod, '__version__', '')}")
    except Exception as e:  # noqa: BLE001
        print(f"FAIL  {name:18s} {e}")

import cv2  # noqa: E402
import torch  # noqa: E402

assert hasattr(cv2, "grabCut"), "OpenCV build lacks GrabCut"
if torch.cuda.is_available():
    dev = f"cuda ({torch.cuda.get_device_name(0)})"
elif torch.backends.mps.is_available():
    dev = "mps (Apple Silicon)"
else:
    dev = "cpu"
print(f"\nCompute device: {dev}")
