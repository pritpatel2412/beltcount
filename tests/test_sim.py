"""Tests for synthetic belt simulator (Phase 1)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from sim.belt_sim import generate_scenario, load_scenarios


def test_regular_and_uneven_sim_generation(tmp_path: Path) -> None:
    scenarios = load_scenarios()
    assert "regular" in scenarios
    assert "uneven" in scenarios

    v_reg, g_reg = generate_scenario("regular", scenarios["regular"], tmp_path, fps=10.0, duration_override=12.0)
    assert v_reg.exists() and v_reg.stat().st_size > 1000
    gt = json.loads(g_reg.read_text(encoding="utf-8"))
    assert gt["true_count"] >= 4
    assert len(gt["frames"]) == 120

    H = np.array(gt["calib"]["H"], dtype=np.float64)
    a4 = np.array([gt["calib"]["a4_corners_px"]], dtype=np.float64)
    rect = cv2.perspectiveTransform(a4, H)[0]
    w_m = float(np.linalg.norm(rect[1] - rect[0]))
    h_m = float(np.linalg.norm(rect[3] - rect[0]))
    assert abs(w_m - 0.297) < 1e-4
    assert abs(h_m - 0.210) < 1e-4

    cap = cv2.VideoCapture(str(v_reg))
    assert cap.isOpened()
    ok, frame = cap.read()
    cap.release()
    assert ok and frame.shape == (720, 1280, 3)

    v_un, g_un = generate_scenario("uneven", scenarios["uneven"], tmp_path, fps=5.0, duration_override=10.0)
    assert v_un.exists() and g_un.exists()
