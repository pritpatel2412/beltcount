"""Detector factory helpers."""

from __future__ import annotations

import numpy as np

from beltcount.config import DetectorConfig
from beltcount.detectors.base import Det, Detector
from beltcount.detectors.hsv_cc import HsvCcDetector
from beltcount.detectors.yolo26_onnx import Yolo26OnnxDetector


def create_detector(cfg: DetectorConfig, roi_mask: np.ndarray | None = None) -> Detector:
    """Instantiate configured detector backend."""
    name = cfg.backend.strip().lower()
    if name == "hsv_cc":
        return HsvCcDetector(cfg=cfg, roi_mask=roi_mask)
    if name == "yolo26_onnx":
        return Yolo26OnnxDetector(cfg=cfg, roi_mask=roi_mask)
    raise ValueError(f"Unknown detector backend '{cfg.backend}'")


__all__ = ["Det", "Detector", "HsvCcDetector", "Yolo26OnnxDetector", "create_detector"]
