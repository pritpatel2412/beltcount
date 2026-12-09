"""Unit tests for hsv_cc and yolo26_onnx detector backends."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from beltcount.config import DetectorConfig
from beltcount.detectors import create_detector
from beltcount.detectors.hsv_cc import HsvCcDetector
from beltcount.detectors.yolo26_onnx import Yolo26OnnxDetector
from sim.belt_sim import generate_scenario, load_scenarios


def test_hsv_cc_detects_sim_objects_and_respects_roi(tmp_path: Path) -> None:
    sc = load_scenarios()["regular"]
    vp, gp = generate_scenario("regular", sc, tmp_path, fps=10.0, duration_override=5.0)
    gt = json.loads(gp.read_text(encoding="utf-8"))

    cap = cv2.VideoCapture(str(vp))
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()

    # Check frame with visible objects inside belt ROI
    found_match = False
    det = HsvCcDetector()
    for f_idx, fr in enumerate(frames):
        gt_objs = gt["frames"][f_idx]["objects"]
        if not gt_objs:
            continue
        preds = det.detect(fr)
        assert len(preds) >= 1
        assert preds[0].bottom_center[1] == pytest.approx(preds[0].y2)
        found_match = True
        break
    assert found_match

    # Zero-out ROI mask excludes detections
    zero_mask = np.zeros((720, 1280), dtype=np.uint8)
    det_masked = create_detector(DetectorConfig(backend="hsv_cc"), roi_mask=zero_mask)
    assert det_masked.detect(frames[f_idx]) == []


def test_yolo26_onnx_runs_if_exported_or_errors_cleanly(tmp_path: Path) -> None:
    missing = tmp_path / "missing.onnx"
    with pytest.raises(FileNotFoundError):
        Yolo26OnnxDetector(DetectorConfig(backend="yolo26_onnx", model_path=str(missing)))

    weights = Path("weights/yolo26n.onnx")
    if not weights.exists():
        pytest.skip("weights/yolo26n.onnx not exported yet")

    det = Yolo26OnnxDetector(DetectorConfig(backend="yolo26_onnx", model_path=str(weights), conf_thresh=0.35))
    img = np.full((720, 1280, 3), 120, dtype=np.uint8)
    assert det.detect(img) == []

    # Verify real COCO detections on bundled sample image if ultralytics assets exist
    try:
        import os

        os.environ.setdefault("YOLO_CONFIG_DIR", str(Path("results/tmp/ultralytics").resolve()))
        import ultralytics

        bus_img = Path(ultralytics.__file__).resolve().parent / "assets" / "bus.jpg"
        if bus_img.exists():
            frame = cv2.imread(str(bus_img))
            out = det.detect(frame)
            assert len(out) >= 4
            assert any(d.cls == 5 for d in out)  # bus class in COCO
    except ImportError:
        pass
