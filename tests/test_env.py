def test_core_imports():
    import cv2, segment_anything, sam2, torch  # noqa: F401
    import orchard_sam

    assert hasattr(cv2, "grabCut")
    assert orchard_sam.__version__
