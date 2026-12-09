"""Real-clip evaluation tooling for Part B (B3 detector choice, B6-B8 test evaluation)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Sequence

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from beltcount.belt_motion import BeltMotionEstimator
from beltcount.belt_state import BeltStateMachine
from beltcount.calib import BeltCalibration
from beltcount.config import AppConfig, DetectorConfig, load_config
from beltcount.detectors import create_detector
from beltcount.flux import FluxCounter, split_touching_dets
from beltcount.ledger import BeltLedger
from beltcount.reconcile import CountReconciler
from eval.metrics import compute_count_error, compute_timed_pr


def _load_real_gt(gt_csv: Path) -> dict[str, Any]:
    """Parse real-clip GT CSV (supports t_cross, belt_speed_mps, stop_start_s, obj_speed_mps rows)."""
    crossings: list[float] = []
    belt_segs: list[tuple[float, float, float]] = []
    obj_speeds: list[tuple[float, float]] = []
    stops: list[tuple[float, float]] = []
    with gt_csv.open(encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            kind = (row.get("type") or "cross").strip().lower()
            if kind == "cross" and row.get("t"):
                crossings.append(float(row["t"]))
            elif kind == "belt" and row.get("v_belt"):
                belt_segs.append((float(row["t_start"]), float(row["t_end"]), float(row["v_belt"])))
            elif kind == "obj_speed" and row.get("v_obj"):
                obj_speeds.append((float(row["t"]), float(row["v_obj"])))
            elif kind == "stop" and row.get("t_start"):
                stops.append((float(row["t_start"]), float(row["t_end"])))
    return {"crossings": crossings, "belt_segs": belt_segs, "obj_speeds": obj_speeds, "stops": stops}


def run_detector_choice(clip: Path, calib_yaml: Path, out_md: Path, n_samples: int = 60) -> None:
    """B3: Benchmark YOLO26n (480/640) vs HSV+CC on 60 sampled frames from clip1_tune."""
    cfg = load_config(calib_yaml)
    cal = BeltCalibration.from_config(cfg.calib)
    cap = cv2.VideoCapture(str(clip))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open {clip}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    indices = np.linspace(0, max(0, total - 1), min(n_samples, max(1, total)), dtype=int)

    frames: list[np.ndarray] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, fr = cap.read()
        if ok:
            frames.append(fr)
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames read from {clip}")
    roi_mask = cal.roi_mask(frames[0].shape[0], frames[0].shape[1])

    backends = [
        ("hsv_cc", DetectorConfig(backend="hsv_cc")),
        ("yolo26n_480", DetectorConfig(backend="yolo26n_onnx", weights="weights/yolo26n_480.onnx", imgsz=480)),
        ("yolo26n_640", DetectorConfig(backend="yolo26n_onnx", weights="weights/yolo26n.onnx", imgsz=640)),
    ]
    lines = ["# Detector Choice on Real Clip (`results/detector_choice.md`)", "", "| Backend | Frames | Total Detections | Mean Dets/Frame |", "|---|---:|---:|---:|"]
    for name, dcfg in backends:
        det = create_detector(dcfg, roi_mask=roi_mask)
        tot_d = sum(len(det.detect(fr)) for fr in frames)
        lines.append(f"| `{name}` | {len(frames)} | {tot_d} | {tot_d / len(frames):.2f} |")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_md}")


def evaluate_real_clip(clip: Path, calib_yaml: Path, gt_csv: Path, out_dir: Path) -> None:
    """B6-B8: Evaluate clip2_test against GT CSV and emit results/real_clip.md + plots."""
    cfg = load_config(calib_yaml)
    cal = BeltCalibration.from_config(cfg.calib)
    gt = _load_real_gt(gt_csv)
    cap = cv2.VideoCapture(str(clip))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open {clip}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or cfg.calib.fps_hint or 25.0)

    motion = BeltMotionEstimator(cal, cfg.motion, cfg.preprocess)
    sm = BeltStateMachine(cfg.state, v_nominal=cfg.calib.v_nominal_mps)
    ledger = BeltLedger(cal, cfg.ledger, det_stride=cfg.detector.det_stride)
    flux = FluxCounter(cal, cfg.flux)
    rec = CountReconciler(cfg.ledger.split_ratio)
    det = None

    ts_all: list[float] = []
    vs_all: list[float] = []
    pred_cross_t: list[float] = []
    idx = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        t = idx / fps
        if det is None:
            det = create_detector(cfg.detector, roi_mask=cal.roi_mask(fr.shape[0], fr.shape[1]))
        mo = motion.step(fr, t)
        so = sm.step(t, mo.v_belt, mo.conf, mo.source, v_raw=mo.v_raw)
        did_det = (idx % max(1, cfg.detector.det_stride)) == 0
        rd = det.detect(fr) if did_det else []
        sd = split_touching_dets(rd, cal, ledger.L_nominal_m, cfg.ledger.split_ratio) if did_det else []
        lo = ledger.step(t, mo.S, mo.v_belt, so.state, so.v_nom, dets=sd, did_detect=did_det)
        fo = flux.step(t, mo.S, mo.dS, so.state, rd, lo.L_nominal_m, did_detect=did_det)
        rec.record_ledger_events(lo.events)
        rr = rec.step(lo.count, fo.flux_count, fo.closed_run, lo.L_nominal_m, t, mo.v_belt)
        pred_cross_t.extend(float(ev["t"]) for ev in lo.events if ev["type"] == "COUNT")
        ts_all.append(t)
        vs_all.append(mo.v_belt)
        idx += 1
    cap.release()
    final_cnt = rec.step(ledger.count, flux.flux_count, flux.flush(ledger.L_nominal_m), ledger.L_nominal_m, ts_all[-1] if ts_all else 0.0, 0.0).reconciled_count

    gt_cnt = len(gt["crossings"])
    err, err_pct = compute_count_error(final_cnt, gt_cnt) if gt_cnt > 0 else (0, 0.0)
    prec, rec_v = compute_timed_pr(pred_cross_t, gt["crossings"], tol_s=0.5) if gt_cnt > 0 else (1.0, 1.0)

    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.6, 4.0), dpi=150)
    ax.plot(ts_all, vs_all, color="#1b9e77", label="Estimated v_belt")
    for t0, t1, vg in gt["belt_segs"]:
        ax.plot([t0, t1], [vg, vg], "--", color="#d95f02", linewidth=2, label="GT segment")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Belt Speed (m/s)")
    ax.set_title("Real Clip Belt Speed vs GT")
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(out_dir / "real_belt_speed.png", dpi=150)
    plt.close(fig)

    md = [
        "# Real Clip Evaluation (`results/real_clip.md`)",
        "",
        f"- **Clip**: `{clip}` (`{fps:.1f} FPS`, `{len(ts_all)}` frames)",
        f"- **Count**: Pred `{final_cnt}` vs GT `{gt_cnt}` (Err `{err}`, `{err_pct:.2f}%`) | Timed P/R (±0.5 s): `{prec:.3f} / {rec_v:.3f}`",
        "",
        "![Real Belt Speed](real_belt_speed.png)",
    ]
    (out_dir / "real_clip.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {out_dir / 'real_clip.md'}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.eval_real")
    parser.add_argument("--mode", choices=["detector_choice", "eval"], required=True)
    parser.add_argument("--clip", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--gt", default=None)
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args(argv)
    if args.mode == "detector_choice":
        run_detector_choice(Path(args.clip), Path(args.config), Path(args.out_dir) / "detector_choice.md")
    else:
        if not args.gt:
            raise SystemExit("--gt CSV is required in eval mode")
        evaluate_real_clip(Path(args.clip), Path(args.config), Path(args.gt), Path(args.out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
