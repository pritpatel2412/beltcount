"""Diagnose COUNT and RECONCILE events against ground-truth crossings."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from beltcount.belt_motion import BeltMotionEstimator
from beltcount.belt_state import BeltStateMachine
from beltcount.calib import BeltCalibration
from beltcount.config import FluxConfig, LedgerConfig
from beltcount.detectors.hsv_cc import HsvCcDetector
from beltcount.flux import FluxCounter, split_touching_dets
from beltcount.ledger import BeltLedger
from beltcount.reconcile import CountReconciler
from sim.belt_sim import generate_scenario, load_scenarios

DEFAULT_TARGETS: tuple[tuple[str, int], ...] = (
    ("regular", 5),
    ("uneven", 5),
    ("touching", 5),
    ("stop_start", 5),
    ("reverse", 5),
    ("light", 5),
    ("detector_dropout", 5),
    ("detector_dropout", 10),
)


def _classify_event(
    t: float,
    b_val: float,
    is_split: bool,
    gt_crossings: list[tuple[float, int]],
    used_gt: set[int],
    counted_bs: list[tuple[float, int]],
    active_ids_history: dict[int, int],
    entry_id: int,
    L_nom: float,
) -> str:
    """Classify a COUNT event into true | duplicate | split_misfire | ghost_revived | phantom."""
    # Check nearest unused GT crossing within +/-0.5s
    best_j = -1
    best_dt = 0.51
    for j, (tg, _) in enumerate(gt_crossings):
        if j in used_gt:
            continue
        dt = abs(t - tg)
        if dt <= 0.50 and dt < best_dt:
            best_dt = dt
            best_j = j
    if best_j >= 0:
        used_gt.add(best_j)
        return "true"

    # Unmatched: determine why
    for prev_b, _ in counted_bs:
        if abs(b_val - prev_b) <= 0.65 * L_nom:
            return "split_misfire" if is_split else "duplicate"
    if is_split:
        return "split_misfire"
    if entry_id in active_ids_history and active_ids_history[entry_id] > 0:
        return "ghost_revived"
    return "phantom"


def diagnose_run(scenario: str, fps: int, cache_dir: Path, out_dir: Path) -> dict[str, int]:
    """Run Belt-Frame Ledger + Flux on one clip and emit results/diagnose_<scenario>_<fps>.csv."""
    vp = cache_dir / f"{scenario}_{fps}fps.mp4"
    gp = cache_dir / f"{scenario}_{fps}fps_gt.json"
    if not vp.exists() or not gp.exists():
        sc = load_scenarios()[scenario]
        vp, gp = generate_scenario(scenario, sc, cache_dir, fps=float(fps))

    gt = json.loads(gp.read_text(encoding="utf-8"))
    c = gt["calib"]
    cal = BeltCalibration(
        H=np.array(c["H"], dtype=np.float64),
        roi_poly_px=np.array(c["roi_poly_px"], dtype=np.float64),
        count_line_px=np.array(c["count_line_px"], dtype=np.float64),
        count_line_X=float(c["count_line_X"]),
        L_nominal_m=float(c["L_nominal_m"]),
        W_obj_m=float(c["W_obj_m"]),
    )
    motion = BeltMotionEstimator(cal)
    sm = BeltStateMachine(v_nominal=float(c["v_nominal_mps"]))
    det = HsvCcDetector(roi_mask=cal.roi_mask(int(gt["height"]), int(gt["width"])))
    ledger = BeltLedger(cal, LedgerConfig())
    flux = FluxCounter(cal, FluxConfig(line_band_m=0.02))
    rec = CountReconciler()

    gt_crossings = [
        (float(cr["t"]), int(obj["id"]))
        for obj in gt["objects"]
        for cr in obj.get("crossings", [])
        if int(cr.get("dir", 1)) == 1
    ]
    used_gt: set[int] = set()
    counted_bs: list[tuple[float, int]] = []
    miss_max: dict[int, int] = {}
    rows: list[dict[str, Any]] = []
    counts_by_cls = {"true": 0, "duplicate": 0, "split_misfire": 0, "ghost_revived": 0, "phantom": 0, "reconcile_adj": 0}

    cap = cv2.VideoCapture(str(vp))
    idx = 0
    last_v_hint: float | None = None
    final_count = 0
    while True:
        ok, fr = cap.read()
        if not ok or idx >= len(gt["frames"]):
            break
        t = float(gt["frames"][idx]["t"])
        mo = motion.step(fr, t, ledger_v_hint=last_v_hint)
        so = sm.step(t, mo.v_belt, mo.conf, mo.source, v_raw=mo.v_raw)
        raw_dets = det.detect(fr)
        split_dets = split_touching_dets(raw_dets, cal, ledger.L_nominal_m)
        lo = ledger.step(t, mo.S, mo.v_belt, so.state, so.v_nom, dets=split_dets, did_detect=True)
        fo = flux.step(t, mo.S, mo.dS, so.state, raw_dets, lo.L_nominal_m, did_detect=True)
        rec.record_ledger_events(lo.events)
        rr = rec.step(lo.count, fo.flux_count, fo.closed_run, lo.L_nominal_m, t, mo.v_belt)
        final_count = rr.reconciled_count

        for tr in lo.active_tracks:
            miss_max[tr.id] = max(miss_max.get(tr.id, 0), tr.miss)

        entry_map = {tr.id: tr for tr in lo.active_tracks + ledger.archived}
        for ev in lo.events:
            if ev["type"] != "COUNT":
                continue
            eid = int(ev["id"])
            tr_obj = entry_map.get(eid)
            b_val = tr_obj.b if tr_obj is not None else (cal.count_line_X - mo.S)
            is_split = bool(tr_obj.split) if tr_obj is not None else False
            cls_lbl = _classify_event(
                float(ev["t"]), b_val, is_split, gt_crossings, used_gt,
                counted_bs, miss_max, eid, lo.L_nominal_m,
            )
            counted_bs.append((b_val, eid))
            counts_by_cls[cls_lbl] += 1
            rows.append({
                "frame": idx,
                "t": round(float(ev["t"]), 3),
                "source": "LEDGER_COUNT",
                "id": eid,
                "b": round(b_val, 4),
                "S": round(mo.S, 4),
                "split": is_split,
                "class": cls_lbl,
                "ledger_count": lo.count,
                "reconciled_count": final_count,
            })

        if rr.event is not None and rr.event.get("preferred") == "flux":
            adj = int(rr.event["n_flux"]) - int(rr.event["n_ledger"])
            counts_by_cls["reconcile_adj"] += adj
            rows.append({
                "frame": idx,
                "t": round(t, 3),
                "source": "RECONCILE_FLUX",
                "id": -1,
                "b": round(cal.count_line_X - mo.S, 4),
                "S": round(mo.S, 4),
                "split": True,
                "class": "reconcile_adj",
                "ledger_count": lo.count,
                "reconciled_count": final_count,
            })

        if so.state == "RUNNING" and abs(mo.v_belt) > 0.05:
            last_v_hint = mo.v_belt
        idx += 1
    cap.release()

    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"diagnose_{scenario}_{fps}.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as fp:
        fields = ["frame", "t", "source", "id", "b", "S", "split", "class", "ledger_count", "reconciled_count"]
        w = csv.DictWriter(fp, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    print(
        f"{scenario}@{fps}fps | GT={gt['true_count']} pred={final_count} (missed_gt={len(gt_crossings) - len(used_gt)}) | "
        + " ".join(f"{k}={v}" for k, v in counts_by_cls.items())
    )
    return counts_by_cls


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.diagnose_counts")
    parser.add_argument("--cache-dir", default="results/tmp/eval_120s")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args(argv)
    for sc, fps in DEFAULT_TARGETS:
        diagnose_run(sc, fps, Path(args.cache_dir), Path(args.out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
