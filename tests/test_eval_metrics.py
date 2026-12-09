"""Unit tests for ByteTrack baseline and evaluation metric calculations."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from baselines.bytetrack_line import ByteTrackLineBaseline
from beltcount.calib import BeltCalibration
from beltcount.detectors.base import Det
from eval.metrics import (
    compute_belt_speed_mape,
    compute_count_error,
    compute_id_switches,
    compute_object_speed_mape,
    compute_stop_latencies,
    compute_timed_pr,
)
from sim.belt_sim import build_camera_homography


def test_eval_metrics_calculations() -> None:
    err, pct = compute_count_error(49, 50)
    assert err == 1 and pct == 2.0

    prec, rec = compute_timed_pr([1.0, 2.2, 5.0], [1.1, 2.0, 3.5], tol_s=0.5)
    assert prec == pytest.approx(2 / 3, abs=1e-4)
    assert rec == pytest.approx(2 / 3, abs=1e-4)

    ts = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
    vg = [0.4, 0.4, 0.4, 0.4, 0.4, 0.4]
    vp = [0.4, 0.4, 0.42, 0.38, 0.4, 0.4]
    assert compute_belt_speed_mape(ts, vp, vg) < 4.0

    lats = compute_stop_latencies([1.0, 1.2, 1.4, 1.5], ["RUNNING", "RUNNING", "STOPPED", "STOPPED"], [[1.05, 2.0]])
    assert lats == [0.35]

    mape_obj = compute_object_speed_mape(
        [{"t": 2.1, "v_obj": 0.38}],
        [{"crossings": [{"t": 2.0, "v_obj": 0.40, "dir": 1}]}],
    )
    assert mape_obj == pytest.approx(5.0)
    assert compute_object_speed_mape([], [{"crossings": [{"t": 2.0, "v_obj": 0.40, "dir": 1}]}]) is None

    gt_frames = [
        {"objects": [{"id": 1, "bbox": [10, 10, 50, 50], "dropped": False}]},
        {"objects": [{"id": 1, "bbox": [20, 10, 60, 50], "dropped": False}]},
        {"objects": [{"id": 1, "bbox": [30, 10, 70, 50], "dropped": False}]},
    ]
    tracks = [
        [(10, (10, 10, 50, 50))],
        [(10, (20, 10, 60, 50))],
        [(11, (30, 10, 70, 50))],
    ]
    assert compute_id_switches(tracks, gt_frames) == 1


def test_bytetrack_baseline_counts_steady_objects() -> None:
    M = build_camera_homography(tilt_deg=30.0, yaw_deg=0.0)
    H = np.linalg.inv(M)
    H /= H[2, 2]
    roi = cv2.perspectiveTransform(np.array([[[0.1, 0.04], [1.5, 0.04], [1.5, 0.46], [0.1, 0.46]]]), M)[0]
    line = cv2.perspectiveTransform(np.array([[[0.8, 0.04], [0.8, 0.46]]]), M)[0]
    cal = BeltCalibration(H=H, roi_poly_px=roi, count_line_px=line, count_line_X=0.80)

    baseline = ByteTrackLineBaseline(cal, fps=25.0)
    dt = 0.04
    v = 0.36
    for k in range(60):
        x = 0.30 + k * v * dt
        pts = np.array([[[x - 0.05, 0.20], [x + 0.05, 0.30]]], dtype=np.float64)
        p = cv2.perspectiveTransform(pts, M)[0]
        det = Det(float(min(p[:, 0])), float(min(p[:, 1])), float(max(p[:, 0])), float(max(p[:, 1])), 0.9, 0)
        cnt, vb, tracks = baseline.step(k * dt, [det])
    assert cnt == 1
    assert vb == pytest.approx(v, rel=0.15)
    assert len(tracks) == 1


def test_eval_plots_and_summary_table(tmp_path: Path) -> None:
    from pathlib import Path
    from eval.plots import plot_compute_pareto, plot_fps_robustness, plot_summary_table

    rows = [
        {
            "scenario": "regular", "fps": f, "err_pct_a_def": 100.0 if f == 5 else 0.0,
            "err_pct_a_tuned": 2.0 if f == 5 else 0.0, "err_pct_b": 0.0,
            "bmape_b": 0.9, "bmape_a_tuned": 1.1,
        }
        for f in (25, 10, 5)
    ]
    timing = {
        "motion": {"median": 14.0}, "state": {"median": 0.1}, "ledger": {"median": 0.4},
        "detect_hsv_cc": {"median": 4.5}, "detect_yolo26n_480": {"median": 26.9},
    }
    pareto = [{"stride": s, "ms_hsv": 14.5 + 4.5 / s, "mean_err_pct": 0.2 * s} for s in (1, 2, 3, 5)]
    for p in (
        plot_fps_robustness(rows, tmp_path / "fps.png"),
        plot_compute_pareto(pareto, tmp_path / "par.png"),
        plot_summary_table(rows, timing, tmp_path / "tbl.png"),
    ):
        assert Path(p).exists() and Path(p).stat().st_size > 1000
