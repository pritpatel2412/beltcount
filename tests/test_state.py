"""Unit tests for BeltStateMachine hysteresis and Phase 2 ramp/stop_start sim acceptance."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from beltcount.belt_motion import BeltMotionEstimator
from beltcount.belt_state import BeltStateMachine
from beltcount.calib import BeltCalibration
from sim.belt_sim import generate_scenario, load_scenarios


def test_state_hysteresis_stop_slow_reverse_unknown() -> None:
    sm = BeltStateMachine(v_nominal=0.40)
    dt = 0.05

    # Normal running
    for k in range(10):
        out = sm.step(k * dt, 0.40, conf=0.9)
    assert out.state == "RUNNING" and not out.is_stopped

    # Brief 0.2 s zero dip (< 0.4 s) must NOT enter STOPPED
    for k in range(10, 14):
        out = sm.step(k * dt, 0.01, conf=0.9)
    assert out.state != "STOPPED"

    # Sustained stop (>= 0.4 s) enters STOPPED
    for k in range(14, 24):
        out = sm.step(k * dt, 0.01, conf=0.9)
    assert out.state == "STOPPED" and out.is_stopped

    # Brief 0.1 s blip in STOPPED must NOT exit
    out = sm.step(24 * dt, 0.08, conf=0.9)
    assert out.state == "STOPPED"

    # Exit STOPPED into SLOW when > 0.15*v_nom (0.06) for >= 0.2 s
    for k in range(25, 31):
        out = sm.step(k * dt, 0.15, conf=0.9)
    assert out.state == "SLOW" and len(out.stop_durations) == 1

    # Reverse >= 0.3 s enters REVERSED
    for k in range(31, 40):
        out = sm.step(k * dt, -0.20, conf=0.9)
    assert out.state == "REVERSED"

    # Low conf enters UNKNOWN, recovers when conf restores
    out = sm.step(40 * dt, 0.40, conf=0.05)
    assert out.state == "UNKNOWN"
    out = sm.step(41 * dt, 0.40, conf=0.9)
    assert out.state == "RUNNING"


def _eval_motion_on_video(video_path: Path, gt_path: Path) -> tuple[float, list[float]]:
    """Measure steady-state belt speed MAPE (%) and stop detection latencies (s)."""
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    cal = BeltCalibration(
        H=np.array(gt["calib"]["H"], dtype=np.float64),
        roi_poly_px=np.array(gt["calib"]["roi_poly_px"], dtype=np.float64),
        count_line_px=np.array(gt["calib"]["count_line_px"], dtype=np.float64),
        count_line_X=float(gt["calib"]["count_line_X"]),
    )
    motion = BeltMotionEstimator(cal)
    sm = BeltStateMachine(v_nominal=float(gt["calib"]["v_nominal_mps"]))

    cap = cv2.VideoCapture(str(video_path))
    assert cap.isOpened()
    frames_gt = gt["frames"]
    t_all, v_true_all, v_est_all, st_est_all = [], [], [], []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or idx >= len(frames_gt):
            break
        t = float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
        if idx == 0 and t == 0.0:
            t = float(frames_gt[idx]["t"])
        elif idx > 0 and t <= t_all[-1]:
            t = float(frames_gt[idx]["t"])
        mo = motion.step(frame, t)
        so = sm.step(t, mo.v_belt, mo.conf, mo.source, v_raw=mo.v_raw)
        t_all.append(t)
        v_true_all.append(float(frames_gt[idx]["v_belt"]))
        v_est_all.append(mo.v_belt)
        st_est_all.append(so.state)
        idx += 1
    cap.release()

    t_arr = np.asarray(t_all)
    vt = np.asarray(v_true_all)
    ve = np.asarray(v_est_all)

    # Steady-state mask: exclude first 0.5 s, zero-speed segments, and +/-0.5 s around speed transitions
    dv = np.abs(np.diff(vt, prepend=vt[0])) > 0.02
    near_trans = np.zeros_like(vt, dtype=bool)
    for tr_t in t_arr[dv]:
        near_trans |= np.abs(t_arr - tr_t) <= 0.5
    steady = (t_arr >= 0.5) & (np.abs(vt) > 0.05) & (~near_trans)
    mape = float(np.mean(np.abs(ve[steady] - vt[steady]) / np.abs(vt[steady])) * 100.0)

    latencies: list[float] = []
    for t_start, _ in gt.get("stops", []):
        for k in range(len(t_arr)):
            if t_arr[k] >= t_start and st_est_all[k] == "STOPPED":
                latencies.append(float(t_arr[k] - t_start))
                break
    return mape, latencies


def test_phase2_ramp_and_stop_start_acceptance(tmp_path: Path) -> None:
    scenarios = load_scenarios()
    v_ramp, g_ramp = generate_scenario("ramp", scenarios["ramp"], tmp_path, fps=25.0, duration_override=25.0)
    mape_ramp, _ = _eval_motion_on_video(v_ramp, g_ramp)
    print(f"\n[Phase 2] ramp MAPE={mape_ramp:.3f}%")
    assert mape_ramp <= 3.0, f"ramp steady-state MAPE {mape_ramp:.2f}% > 3%"

    stop_cfg = dict(scenarios["stop_start"])
    stop_cfg["stop_count"] = 3
    v_ss, g_ss = generate_scenario("stop_start", stop_cfg, tmp_path, fps=25.0, duration_override=30.0)
    mape_ss, latencies = _eval_motion_on_video(v_ss, g_ss)
    print(f"[Phase 2] stop_start MAPE={mape_ss:.3f}%, stop_latencies={[round(x, 3) for x in latencies]}")
    assert mape_ss <= 3.0, f"stop_start steady-state MAPE {mape_ss:.2f}% > 3%"
    assert len(latencies) >= 2
    assert max(latencies) <= 0.50, f"stop detect latency {latencies} exceeded 0.5 s"
