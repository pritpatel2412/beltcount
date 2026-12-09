"""Unit tests for touching splitter, flux counter, reconciler, and sim touching scenario."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from beltcount.belt_motion import BeltMotionEstimator
from beltcount.belt_state import BeltStateMachine
from beltcount.calib import BeltCalibration
from beltcount.config import FluxConfig
from beltcount.detectors.base import Det
from beltcount.detectors.hsv_cc import HsvCcDetector
from beltcount.flux import FluxCounter, FluxRun, split_touching_dets
from beltcount.ledger import BeltLedger
from beltcount.reconcile import CountReconciler
from sim.belt_sim import build_camera_homography, generate_scenario, load_scenarios


def _make_calib_and_proj() -> tuple[BeltCalibration, np.ndarray]:
    M = build_camera_homography(tilt_deg=30.0, yaw_deg=4.0)
    H = np.linalg.inv(M)
    H /= H[2, 2]
    roi = cv2.perspectiveTransform(np.array([[[0.10, 0.04], [1.50, 0.04], [1.50, 0.46], [0.10, 0.46]]]), M)[0]
    line = cv2.perspectiveTransform(np.array([[[0.80, 0.04], [0.80, 0.46]]]), M)[0]
    cal = BeltCalibration(H=H, roi_poly_px=roi, count_line_px=line, count_line_X=0.80, L_nominal_m=0.10, W_obj_m=0.095)
    return cal, M


def _det_span(M: np.ndarray, x0: float, x1: float, y0: float = 0.20, y1: float = 0.30, conf: float = 0.9) -> Det:
    pts = np.array([[[x0, y0], [x1, y1]]], dtype=np.float64)
    p = cv2.perspectiveTransform(pts, M)[0]
    return Det(
        x1=float(min(p[:, 0])), y1=float(min(p[:, 1])),
        x2=float(max(p[:, 0])), y2=float(max(p[:, 1])),
        conf=conf, cls=0,
    )


def test_splitter_and_flux_counter_pairs_triples() -> None:
    cal, M = _make_calib_and_proj()
    merged_triple = _det_span(M, 0.40, 0.70)  # 0.30 m = 3 * L_nom
    split_dets = split_touching_dets([merged_triple], cal, L_med=0.10)
    assert len(split_dets) == 3
    assert all(d.split for d in split_dets)
    assert split_dets[0].conf < merged_triple.conf

    flux = FluxCounter(cal, FluxConfig(line_band_m=0.02))
    dt = 0.04
    v = 0.36
    S = 0.0
    for k in range(35):
        t = k * dt
        x0 = 0.50 + S
        dets = [_det_span(M, x0, x0 + 0.20)]  # touching pair (0.20 m)
        out = flux.step(t, S, v * dt, "RUNNING", dets, L_med=0.10)
        S += v * dt
    assert out.flux_count == 2


def test_reconciler_agree_gap_overcount_and_long_blob_undercount() -> None:
    rec = CountReconciler(split_ratio=1.5)

    # Case 1: Agree (ledger=1, flux=1) -> high conf
    rec.record_ledger_events([{"t": 1.0, "type": "COUNT"}])
    r1 = rec.step(1, 1, FluxRun(0.9, 1.2, 0.3, 0.4, 0.10, 1, 0.10), L_med=0.10, t=1.25, v_belt=0.35)
    assert r1.count_conf == "high" and r1.reconciled_count == 1

    # Case 2: Long blob where ledger undercounted (1) vs flux (3) -> prefers flux -> adj +2
    rec.record_ledger_events([{"t": 2.0, "type": "COUNT"}])
    r2 = rec.step(2, 4, FluxRun(1.9, 2.7, 0.7, 1.0, 0.30, 3, 0.30), L_med=0.10, t=2.75, v_belt=0.35)
    assert r2.event is not None and r2.event["preferred"] == "flux"
    assert r2.reconciled_count == 4 and r2.count_conf == "med"

    # Case 3: Dropout gap splits single normal box into extra flux pulse -> prefers ledger, conf degrades to low
    r3 = rec.step(2, 5, FluxRun(3.1, 3.2, 1.1, 1.15, 0.05, 1, 0.10), L_med=0.10, t=3.25, v_belt=0.35)
    assert r3.event is not None and r3.event["preferred"] == "ledger"
    assert r3.reconciled_count == 4 and r3.count_conf == "low"


def test_phase6_touching_sim_zero_error(tmp_path: Path) -> None:
    sc = load_scenarios()["touching"]
    vp, gp = generate_scenario("touching", sc, tmp_path, fps=25.0, duration_override=20.0)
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
    flux = FluxCounter(cal, FluxConfig(line_band_m=0.02))
    rec = CountReconciler()

    cap = cv2.VideoCapture(str(vp))
    idx = 0
    while True:
        ok, fr = cap.read()
        if not ok or idx >= len(gt["frames"]):
            break
        t = float(gt["frames"][idx]["t"])
        mo = motion.step(fr, t)
        so = sm.step(t, mo.v_belt, mo.conf, mo.source, v_raw=mo.v_raw)
        raw_dets = det.detect(fr)
        split_dets = split_touching_dets(raw_dets, cal, ledger.L_nominal_m)
        lo = ledger.step(t, mo.S, mo.v_belt, so.state, so.v_nom, dets=split_dets, did_detect=True)
        fo = flux.step(t, mo.S, mo.dS, so.state, raw_dets, ledger.L_nominal_m, did_detect=True)
        rec.record_ledger_events(lo.events)
        rr = rec.step(lo.count, fo.flux_count, fo.closed_run, ledger.L_nominal_m, t, mo.v_belt)
        idx += 1
    cap.release()
    closed_end = flux.flush(ledger.L_nominal_m)
    if closed_end is not None:
        rr = rec.step(lo.count, flux.flux_count, closed_end, ledger.L_nominal_m, t, mo.v_belt)

    assert rr.reconciled_count == gt["true_count"], f"touching pred={rr.reconciled_count} ledger={lo.count} flux={flux.flux_count} vs gt={gt['true_count']}"
    assert lo.count == gt["true_count"]
