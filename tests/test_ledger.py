"""Unit tests for BeltLedger: belt-frame association, stops, reverse, and dropouts."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from beltcount.calib import BeltCalibration
from beltcount.detectors.base import Det
from beltcount.ledger import BeltLedger
from sim.belt_sim import build_camera_homography


def _make_calib_and_proj() -> tuple[BeltCalibration, np.ndarray]:
    M = build_camera_homography(tilt_deg=32.0, yaw_deg=4.0)
    H = np.linalg.inv(M)
    H /= H[2, 2]
    roi = cv2.perspectiveTransform(np.array([[[0.10, 0.04], [1.50, 0.04], [1.50, 0.46], [0.10, 0.46]]]), M)[0]
    line = cv2.perspectiveTransform(np.array([[[0.80, 0.04], [0.80, 0.46]]]), M)[0]
    cal = BeltCalibration(H=H, roi_poly_px=roi, count_line_px=line, count_line_X=0.80, L_nominal_m=0.10, W_obj_m=0.095)
    return cal, M


def _det_at(M: np.ndarray, X: float, Y: float = 0.25, len_m: float = 0.10, w_m: float = 0.095, conf: float = 0.9) -> Det:
    pts = np.array([[[X - len_m * 0.5, Y - w_m * 0.5], [X + len_m * 0.5, Y + w_m * 0.5]]], dtype=np.float64)
    p = cv2.perspectiveTransform(pts, M)[0]
    x1, y1 = min(p[0, 0], p[1, 0]), min(p[0, 1], p[1, 1])
    x2, y2 = max(p[0, 0], p[1, 0]), max(p[0, 1], p[1, 1])
    return Det(float(x1), float(y1), float(x2), float(y2), conf=conf, cls=0)


def test_prediction_counting_through_8frame_blackout() -> None:
    cal, M = _make_calib_and_proj()
    ledger = BeltLedger(cal)
    dt = 0.04
    v = 0.36
    b = 0.25
    S = 0.0
    events_all = []

    for k in range(60):
        t = k * dt
        X = b + S
        # Blackout when object is near count line (0.72..0.88 m)
        blackout = 0.72 <= X <= 0.88
        dets = [] if blackout else [_det_at(M, X)]
        out = ledger.step(t, S, v, "RUNNING", v, dets=dets, did_detect=True)
        events_all.extend(out.events)
        S += v * dt

    assert out.count == 1
    assert any(e["type"] == "COUNT" for e in events_all)
    # Same object re-detected after blackout keeps ID=1 (no double count)
    assert all(e["id"] == 1 for e in events_all if e["type"] == "COUNT")


def test_stop_under_line_and_reverse_then_forward() -> None:
    cal, M = _make_calib_and_proj()
    ledger = BeltLedger(cal)
    dt = 0.10  # 10 FPS
    v = 0.35
    b = 0.35
    S = 0.0

    for k in range(50):
        t = k * dt
        if 14 <= k < 30:
            # Stopped right after crossing line (X ~ 0.84)
            cur_v = 0.0
            st = "STOPPED"
        elif 30 <= k < 36:
            # Reverse back across line
            cur_v = -0.30
            st = "REVERSED"
        else:
            cur_v = v
            st = "RUNNING"
        X = b + S
        out = ledger.step(t, S, cur_v, st, v, dets=[_det_at(M, X)], did_detect=True)
        S += cur_v * dt

    # Forward cross (+1), stop under line (0), reverse back (-1), forward resume (+1) => net 1
    assert out.count == 1


def test_windowed_object_speed_and_slip_detection() -> None:
    cal, M = _make_calib_and_proj()
    ledger = BeltLedger(cal)
    dt = 0.05
    v_belt = 0.40
    S = 0.0
    events_all = []

    # Object slips (moves at 0.20 m/s while belt moves at 0.40 m/s -> slip = -0.20 m/s)
    x_obj = 0.20
    for k in range(30):
        t = k * dt
        out = ledger.step(t, S, v_belt, "RUNNING", v_belt, dets=[_det_at(M, x_obj)], did_detect=True)
        events_all.extend(out.events)
        S += v_belt * dt
        x_obj += 0.20 * dt

    assert out.active_tracks[0].v_obj == pytest.approx(0.20, abs=0.025)
    assert out.active_tracks[0].slip == pytest.approx(-0.20, abs=0.025)
    assert any(e["type"] == "SLIP" for e in events_all)


def test_ramp_does_not_trigger_false_slip() -> None:
    cal, M = _make_calib_and_proj()
    ledger = BeltLedger(cal)
    dt = 0.05
    S = 0.0
    b = 0.20
    events_all = []

    for k in range(40):
        t = k * dt
        v_cur = 0.40 if k < 15 else max(0.12, 0.40 - (k - 15) * 0.015)
        out = ledger.step(t, S, v_cur, "RUNNING", 0.40, dets=[_det_at(M, b + S)], did_detect=True)
        events_all.extend(out.events)
        S += v_cur * dt

    assert not any(e["type"] == "SLIP" for e in events_all)


def test_phase4_sim_scenarios_zero_count_error(tmp_path: Path) -> None:
    from beltcount.belt_motion import BeltMotionEstimator
    from beltcount.belt_state import BeltStateMachine
    from beltcount.detectors.hsv_cc import HsvCcDetector
    from sim.belt_sim import generate_scenario, load_scenarios

    scenarios = load_scenarios()
    for name in ("regular", "uneven", "stop_start", "detector_dropout", "reverse", "light"):
        sc = dict(scenarios[name])
        if name == "stop_start":
            sc["stop_count"] = 2
        if name == "reverse":
            sc["reverse_start_s"] = 8.0
        vp, gp = generate_scenario(name, sc, tmp_path, fps=25.0, duration_override=16.0)
        import json

        gt = json.loads(gp.read_text(encoding="utf-8"))
        cal = BeltCalibration(
            H=np.array(gt["calib"]["H"], dtype=np.float64),
            roi_poly_px=np.array(gt["calib"]["roi_poly_px"], dtype=np.float64),
            count_line_px=np.array(gt["calib"]["count_line_px"], dtype=np.float64),
            count_line_X=float(gt["calib"]["count_line_X"]),
            L_nominal_m=float(gt["calib"]["L_nominal_m"]),
            W_obj_m=float(gt["calib"]["W_obj_m"]),
        )
        motion = BeltMotionEstimator(cal)
        sm = BeltStateMachine(v_nominal=float(gt["calib"]["v_nominal_mps"]))
        det = HsvCcDetector(roi_mask=cal.roi_mask(720, 1280))
        ledger = BeltLedger(cal)

        cap = cv2.VideoCapture(str(vp))
        idx = 0
        count_events = []
        while True:
            ok, fr = cap.read()
            if not ok or idx >= len(gt["frames"]):
                break
            t = float(gt["frames"][idx]["t"])
            mo = motion.step(fr, t)
            so = sm.step(t, mo.v_belt, mo.conf, mo.source, v_raw=mo.v_raw)
            dets = det.detect(fr)
            lo = ledger.step(t, mo.S, mo.v_belt, so.state, so.v_nom, dets=dets, did_detect=True)
            count_events.extend([e for e in lo.events if e["type"] == "COUNT"])
            idx += 1
        cap.release()

        assert lo.count == gt["true_count"], f"{name}: pred={lo.count} vs gt={gt['true_count']}"
        if count_events:
            v_errs = [abs(e["v_obj"] - gt["calib"]["v_nominal_mps"]) / gt["calib"]["v_nominal_mps"] for e in count_events if name in ("regular", "uneven")]
            if v_errs:
                assert np.mean(v_errs) * 100.0 <= 5.0


def test_phantom_scenario_zero_false_counts(tmp_path: Path) -> None:
    from beltcount.belt_motion import BeltMotionEstimator
    from beltcount.belt_state import BeltStateMachine
    from beltcount.detectors.hsv_cc import HsvCcDetector
    from sim.belt_sim import generate_scenario, load_scenarios
    import json

    sc = dict(load_scenarios()["phantom"])
    for fps in (25.0, 10.0, 5.0):
        vp, gp = generate_scenario("phantom", sc, tmp_path / f"f{int(fps)}", fps=fps, duration_override=15.0)
        gt = json.loads(gp.read_text(encoding="utf-8"))
        cal = BeltCalibration(
            H=np.array(gt["calib"]["H"], dtype=np.float64),
            roi_poly_px=np.array(gt["calib"]["roi_poly_px"], dtype=np.float64),
            count_line_px=np.array(gt["calib"]["count_line_px"], dtype=np.float64),
            count_line_X=float(gt["calib"]["count_line_X"]),
            L_nominal_m=float(gt["calib"]["L_nominal_m"]),
            W_obj_m=float(gt["calib"]["W_obj_m"]),
        )
        motion = BeltMotionEstimator(cal)
        sm = BeltStateMachine(v_nominal=float(gt["calib"]["v_nominal_mps"]))
        det = HsvCcDetector(roi_mask=cal.roi_mask(720, 1280))
        ledger = BeltLedger(cal)

        cap = cv2.VideoCapture(str(vp))
        idx = 0
        while True:
            ok, fr = cap.read()
            if not ok or idx >= len(gt["frames"]):
                break
            t = float(gt["frames"][idx]["t"])
            mo = motion.step(fr, t)
            so = sm.step(t, mo.v_belt, mo.conf, mo.source, v_raw=mo.v_raw)
            lo = ledger.step(t, mo.S, mo.v_belt, so.state, so.v_nom, dets=det.detect(fr), did_detect=True)
            idx += 1
        cap.release()
        assert lo.count == gt["true_count"], f"phantom@{fps}fps: pred={lo.count} vs gt={gt['true_count']}"


def test_low_fps_5fps_stride_and_false_positive_rejection() -> None:
    cal, M = _make_calib_and_proj()
    ledger = BeltLedger(cal, det_stride=2)
    dt = 0.20  # 5 FPS
    v = 0.35
    b = 0.20
    S = 0.0

    for k in range(25):
        t = k * dt
        X = b + S
        did = (k % 2 == 0)
        dets = [_det_at(M, X)] if did else []
        if k == 0:
            # Single-frame spurious false positive far away
            dets.append(_det_at(M, 0.75, Y=0.40))
        out = ledger.step(t, S, v, "RUNNING", v, dets=dets, did_detect=did)
        S += v * dt

    assert out.count == 1
