"""Unit tests for calibration homography, axis rotation, and YAML persistence."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from beltcount.calib import BeltCalibration, compute_a4_homography
from beltcount.config import load_config
from sim.belt_sim import build_camera_homography
from tools.calibrate import calibrate_from_sim_gt


def test_a4_homography_and_axis_rotation() -> None:
    M = build_camera_homography(tilt_deg=32.0, yaw_deg=5.0)
    a4_m = np.array([[0.20, 0.14], [0.20 + 0.297, 0.14], [0.20 + 0.297, 0.14 + 0.210], [0.20, 0.14 + 0.210]])
    hom = np.column_stack([a4_m, np.ones(4)]) @ M.T
    px4 = hom[:, :2] / hom[:, 2:3]

    H = compute_a4_homography(px4, target_size=(0.297, 0.210))
    line_m = np.array([[0.80, 0.05], [0.80, 0.45]])
    lhom = np.column_stack([line_m, np.ones(2)]) @ M.T
    line_px = lhom[:, :2] / lhom[:, 2:3]

    cal = BeltCalibration(H=H, roi_poly_px=px4, count_line_px=line_px, count_line_X=0.0)
    pts_back = cal.pixel_to_belt(px4)
    assert np.linalg.norm(pts_back[1] - pts_back[0]) == pytest.approx(0.297, abs=1e-4)
    assert np.linalg.norm(pts_back[3] - pts_back[0]) == pytest.approx(0.210, abs=1e-4)

    rt = cal.belt_to_pixel(pts_back)
    assert np.allclose(rt, px4, atol=1e-3)

    x_before = cal.count_line_X
    cal.update_axis_alignment(math.radians(15.0))
    assert cal.belt_axis_rad == pytest.approx(math.radians(15.0))
    assert cal.count_line_X != pytest.approx(x_before)
    assert np.allclose(cal.belt_to_pixel(cal.pixel_to_belt(px4)), px4, atol=1e-3)


def test_auto_sim_calibrate_cli_and_mask(tmp_path: Path) -> None:
    gt_file = tmp_path / "sim_gt.json"
    M = build_camera_homography(tilt_deg=30.0, yaw_deg=0.0)

    def _proj(pts: list[list[float]]) -> list[list[float]]:
        arr = np.column_stack([np.array(pts), np.ones(len(pts))]) @ M.T
        xy = arr[:, :2] / arr[:, 2:3]
        return xy.tolist()

    gt_data = {
        "fps": 10.0,
        "calib": {
            "a4_corners_px": _proj([[0.20, 0.14], [0.497, 0.14], [0.497, 0.35], [0.20, 0.35]]),
            "roi_poly_px": _proj([[0.10, 0.04], [1.50, 0.04], [1.50, 0.46], [0.10, 0.46]]),
            "count_line_px": _proj([[0.80, 0.04], [0.80, 0.46]]),
            "L_nominal_m": 0.10,
            "W_obj_m": 0.095,
            "v_nominal_mps": 0.36,
        },
    }
    gt_file.write_text(json.dumps(gt_data), encoding="utf-8")

    out_yaml = tmp_path / "cam.yaml"
    calibrate_from_sim_gt(gt_file, None, out_yaml)
    cfg = load_config(out_yaml)
    bc = BeltCalibration.from_config(cfg.calib)
    mask = bc.roi_mask(720, 1280)
    assert mask.shape == (720, 1280)
    assert int(mask.max()) == 255 and int(mask.min()) == 0
    x_min, x_max, _, _ = bc.roi_belt_bounds()
    assert (x_max - x_min) == pytest.approx(1.40, abs=1e-3)
