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
