"""Unit tests for BeltMotionEstimator (LK+RANSAC, hands/outliers, light, fallbacks)."""

from __future__ import annotations

import numpy as np
import cv2
import pytest

from beltcount.belt_motion import BeltMotionEstimator
from beltcount.calib import BeltCalibration
from sim.belt_sim import (
    BELT_LEN_M,
    BELT_WID_M,
    FRAME_H,
    FRAME_W,
    PX_PER_M,
    RECT_H,
    RECT_W,
    _make_belt_texture,
    _make_floor_bg,
    build_camera_homography,
)


def _make_calib() -> tuple[BeltCalibration, np.ndarray, np.ndarray, np.ndarray]:
    M = build_camera_homography(tilt_deg=32.0, yaw_deg=5.0)
    H = np.linalg.inv(M)
    H /= H[2, 2]
    roi_m = np.array([[0.10, 0.04], [1.50, 0.04], [1.50, 0.46], [0.10, 0.46]], dtype=np.float64)
    roi_px = cv2.perspectiveTransform(roi_m.reshape(1, -1, 2), M)[0]
    line_m = np.array([[0.80, 0.04], [0.80, 0.46]], dtype=np.float64)
    line_px = cv2.perspectiveTransform(line_m.reshape(1, -1, 2), M)[0]
    cal = BeltCalibration(H=H, roi_poly_px=roi_px, count_line_px=line_px, count_line_X=0.80)
    M_rect = M @ np.diag([1.0 / PX_PER_M, 1.0 / PX_PER_M, 1.0])
    return cal, M, M_rect, cv2.warpPerspective(np.full((RECT_H, RECT_W), 255, dtype=np.uint8), M_rect, (FRAME_W, FRAME_H))


def _render_belt_only(
    tex: np.ndarray,
    floor: np.ndarray,
    mask_u8: np.ndarray,
    M_rect: np.ndarray,
    S_m: float,
    luma: int = 0,
    hand_rect: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    shift_px = (S_m * PX_PER_M) % RECT_W
    M_shift = np.array([[1.0, 0.0, shift_px], [0.0, 1.0, 0.0]], dtype=np.float32)
    rect = cv2.warpAffine(tex, M_shift, (RECT_W, RECT_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    warped = cv2.warpPerspective(rect, M_rect, (FRAME_W, FRAME_H))
    frame = floor.copy()
    cv2.copyTo(warped, mask_u8, frame)
    if hand_rect is not None:
        x1, y1, x2, y2 = hand_rect
        cv2.rectangle(frame, (x1, y1), (x2, y2), (160, 185, 220), -1)
        cv2.circle(frame, ((x1 + x2) // 2, (y1 + y2) // 2), 18, (80, 110, 140), -1)
    if luma > 0:
        cv2.add(frame, (luma, luma, luma, 0), dst=frame)
    elif luma < 0:
        cv2.subtract(frame, (-luma, -luma, -luma, 0), dst=frame)
    return frame


def test_lk_constant_reverse_and_hand_rejection() -> None:
    cal, _, M_rect, mask_u8 = _make_calib()
    tex = _make_belt_texture(7)
    floor = _make_floor_bg(7)
    est = BeltMotionEstimator(cal)

    dt = 0.04
    S = 0.0
    v_true = 0.36
    vs_est: list[float] = []
    for k in range(35):
        t = k * dt
        hand = (450 + k * 6, 300, 560 + k * 6, 430) if 15 <= k <= 24 else None
        frame = _render_belt_only(tex, floor, mask_u8, M_rect, S, hand_rect=hand)
        out = est.step(frame, t)
        if k >= 5:
            vs_est.append(out.v_belt)
        S += v_true * dt

    assert np.mean(vs_est) == pytest.approx(v_true, rel=0.03)
    assert est._S == pytest.approx(S - v_true * dt, rel=0.03)

    # Reverse belt motion
    vs_rev: list[float] = []
    for k in range(35, 60):
        t = k * dt
        frame = _render_belt_only(tex, floor, mask_u8, M_rect, S)
        out = est.step(frame, t)
        if k >= 45:
            vs_rev.append(out.v_belt)
        S += (-0.25) * dt
    assert np.mean(vs_rev) < -0.20


def test_light_step_and_featureless_fallbacks() -> None:
    cal, _, M_rect, mask_u8 = _make_calib()
    tex = _make_belt_texture(19)
    floor = _make_floor_bg(19)
    est = BeltMotionEstimator(cal)

    dt = 0.10
    S = 0.0
    flags_seen: list[str] = []
    for k in range(20):
        luma = 45 if k >= 10 else 0
        frame = _render_belt_only(tex, floor, mask_u8, M_rect, S, luma=luma)
        out = est.step(frame, k * dt)
        flags_seen.extend(out.flags)
        if k >= 14:
            assert out.v_belt == pytest.approx(0.30, rel=0.05)
        S += 0.30 * dt
    assert "LIGHT_CHANGE" in flags_seen

    # Featureless belt triggers F2_LEDGER or F3_HOLD and LOW_TEXTURE
    blank = np.full((FRAME_H, FRAME_W, 3), 60, dtype=np.uint8)
    est2 = BeltMotionEstimator(cal)
    est2.step(blank, 0.0)
    out_f2 = est2.step(blank, 0.1, ledger_v_hint=0.35)
    assert out_f2.source == "F2_LEDGER"
    assert "LOW_TEXTURE" in out_f2.flags
    out_f3 = est2.step(blank, 0.2, ledger_v_hint=None)
    assert out_f3.source == "F3_HOLD"
    assert "LOW_TEXTURE" in out_f3.flags
    assert out_f3.conf < out_f2.conf

    # Force LK unavailability (max_features=0) to verify F1_PHASE fallback accuracy & sign
    from beltcount.config import MotionConfig

    est3 = BeltMotionEstimator(cal, motion_cfg=MotionConfig(max_features=0))
    f1_vs: list[float] = []
    f1_sources: list[str] = []
    s3 = 0.0
    for k in range(12):
        fr = _render_belt_only(tex, floor, mask_u8, M_rect, s3)
        o3 = est3.step(fr, k * 0.05)
        if k >= 2:
            f1_vs.append(o3.v_belt)
            f1_sources.append(o3.source)
        s3 += 0.30 * 0.05
    assert "F1_PHASE" in f1_sources
    assert np.mean(f1_vs[-4:]) == pytest.approx(0.30, rel=0.05)
