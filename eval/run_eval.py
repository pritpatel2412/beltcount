"""Automated benchmark suite producing metrics tables, ablations, timing, and plots."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import yaml

from baselines.bytetrack_line import ByteTrackLineBaseline
from beltcount.belt_motion import BeltMotionEstimator
from beltcount.belt_state import BeltStateMachine
from beltcount.calib import BeltCalibration
from beltcount.config import DetectorConfig, FluxConfig, LedgerConfig
from beltcount.detectors.hsv_cc import HsvCcDetector
from beltcount.detectors.yolo26_onnx import Yolo26OnnxDetector
from beltcount.flux import FluxCounter, split_touching_dets
from beltcount.hud import HudRenderer
from beltcount.ledger import BeltLedger
from beltcount.reconcile import CountReconciler
from eval.metrics import (
    compute_belt_speed_mape,
    compute_count_error,
    compute_id_switches,
    compute_object_speed_mape,
    compute_stop_latencies,
    compute_timed_pr,
)
from eval.plots import plot_compute_pareto, plot_fps_robustness, plot_summary_table
from sim.belt_sim import generate_scenario, load_scenarios


def _git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _cpu_info() -> str:
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
    except Exception:
        return platform.processor() or "CPU"


def _calib_from_gt(gt: dict[str, Any]) -> BeltCalibration:
    cal = gt["calib"]
    return BeltCalibration(
        H=np.array(cal["H"], dtype=np.float64),
        roi_poly_px=np.array(cal["roi_poly_px"], dtype=np.float64),
        count_line_px=np.array(cal["count_line_px"], dtype=np.float64),
        count_line_X=float(cal["count_line_X"]),
        L_nominal_m=float(cal["L_nominal_m"]),
        W_obj_m=float(cal["W_obj_m"]),
    )


def _extract_video_cache(video_path: Path, gt: dict[str, Any], cal: BeltCalibration) -> list[dict[str, Any]]:
    """Decode video once and cache (t, motion, state, raw_dets) for controlled A/B/ablation runs."""
    motion = BeltMotionEstimator(cal)
    sm = BeltStateMachine(v_nominal=float(gt["calib"]["v_nominal_mps"]))
    det = HsvCcDetector(roi_mask=cal.roi_mask(int(gt["height"]), int(gt["width"])))

    cap = cv2.VideoCapture(str(video_path))
    cached: list[dict[str, Any]] = []
    idx = 0
    last_v_hint: float | None = None
    while True:
        ok, frame = cap.read()
        if not ok or idx >= len(gt["frames"]):
            break
        t = float(gt["frames"][idx]["t"])
        mo = motion.step(frame, t, ledger_v_hint=last_v_hint)
        so = sm.step(t, mo.v_belt, mo.conf, mo.source, v_raw=mo.v_raw)
        raw_dets = det.detect(frame)
        cached.append({"t": t, "mo": mo, "so": so, "dets": raw_dets})
        if so.state == "RUNNING" and abs(mo.v_belt) > 0.05:
            last_v_hint = mo.v_belt
        idx += 1
    cap.release()
    return cached


def _run_baseline_a(
    cached: list[dict[str, Any]],
    gt: dict[str, Any],
    cal: BeltCalibration,
    fps: float,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run Baseline A (ByteTrack + pixel line crossing) on cached detections."""
    kwargs = dict(params) if params else {}
    base = ByteTrackLineBaseline(cal, fps=fps, **kwargs)
    ts, v_preds, tracks_pf = [], [], []
    cnt = 0
    for item in cached:
        cnt, vb, tracks = base.step(item["t"], item["dets"])
        ts.append(item["t"])
        v_preds.append(vb)
        tracks_pf.append([(tr.id, tr.bbox) for tr in tracks])

    v_gt = [float(fr["v_belt"]) for fr in gt["frames"][: len(cached)]]
    err, err_pct = compute_count_error(cnt, int(gt["true_count"]))
    gt_times = [float(c["t"]) for o in gt["objects"] for c in o.get("crossings", []) if int(c.get("dir", 1)) == 1]
    prec, rec = compute_timed_pr([float(e["t"]) for e in base.count_events], gt_times)
    return {
        "count": cnt,
        "err": err,
        "err_pct": err_pct,
        "prec": prec,
        "rec": rec,
        "belt_mape": compute_belt_speed_mape(ts, v_preds, v_gt),
        "obj_mape": compute_object_speed_mape(base.count_events, gt["objects"]),
        "id_switches": compute_id_switches(tracks_pf, gt["frames"][: len(cached)]),
        "total_tracks": base.total_tracks_seen,
    }


def _run_ours_variant(
    cached: list[dict[str, Any]],
    gt: dict[str, Any],
    cal: BeltCalibration,
    det_stride: int = 1,
    use_flux: bool = True,
    prediction_counting: bool = True,
    use_belt_odom_assoc: bool = True,
) -> dict[str, Any]:
    """Run Belt-Frame Ledger (B or ablation B1/B2/B3) on cached motion + detections."""
    ledger = BeltLedger(
        cal,
        LedgerConfig(),
        det_stride=det_stride,
        prediction_counting=prediction_counting,
        use_belt_odom_assoc=use_belt_odom_assoc,
    )
    flux = FluxCounter(cal, FluxConfig(line_band_m=0.02)) if use_flux else None
    rec = CountReconciler() if use_flux else None

    ts, v_preds, st_preds, tracks_pf, count_events = [], [], [], [], []
    final_count = 0
    lo = None
    for f_idx, item in enumerate(cached):
        t, mo, so, raw_dets = item["t"], item["mo"], item["so"], item["dets"]
        did_detect = (f_idx % max(1, det_stride)) == 0
        used_raw = raw_dets if did_detect else []
        dets = split_touching_dets(used_raw, cal, ledger.L_nominal_m) if (did_detect and use_flux) else used_raw
        lo = ledger.step(t, mo.S, mo.v_belt, so.state, so.v_nom, dets=dets, did_detect=did_detect)
        count_events.extend(e for e in lo.events if e["type"] == "COUNT")

        if flux is not None and rec is not None:
            fo = flux.step(t, mo.S, mo.dS, so.state, used_raw, lo.L_nominal_m, did_detect=did_detect)
            rec.record_ledger_events(lo.events)
            rr = rec.step(lo.count, fo.flux_count, fo.closed_run, lo.L_nominal_m, t, mo.v_belt)
            final_count = rr.reconciled_count
        else:
            final_count = lo.count

        ts.append(t)
        v_preds.append(mo.v_belt)
        st_preds.append(so.state)
        tracks_pf.append([(tr.id, tr.bbox) for tr in lo.active_tracks])

    if flux is not None and rec is not None and ts and lo is not None:
        end_run = flux.flush(ledger.L_nominal_m)
        if end_run is not None:
            final_count = rec.step(lo.count, flux.flux_count, end_run, ledger.L_nominal_m, ts[-1], 0.0).reconciled_count

    v_gt = [float(fr["v_belt"]) for fr in gt["frames"][: len(cached)]]
    err, err_pct = compute_count_error(final_count, int(gt["true_count"]))
    gt_times = [float(c["t"]) for o in gt["objects"] for c in o.get("crossings", []) if int(c.get("dir", 1)) == 1]
    prec, rec_pr = compute_timed_pr([float(e["t"]) for e in count_events], gt_times)
    lats = compute_stop_latencies(ts, st_preds, gt.get("stops", []))
    return {
        "count": final_count,
        "err": err,
        "err_pct": err_pct,
        "prec": prec,
        "rec": rec_pr,
        "belt_mape": compute_belt_speed_mape(ts, v_preds, v_gt),
        "obj_mape": compute_object_speed_mape(count_events, gt["objects"]),
        "id_switches": compute_id_switches(tracks_pf, gt["frames"][: len(cached)]),
        "stop_lat_mean": round(float(np.mean(lats)), 3) if lats else None,
        "stop_lat_max": round(float(np.max(lats)), 3) if lats else None,
    }


def _eval_one_job(task: tuple[str, dict[str, Any], int, str, float | None, bool, dict[str, Any] | None]) -> dict[str, Any]:
    """Worker evaluating one (scenario, fps) clip including A-default, A-tuned, B, ablations, and strides."""
    cv2.setNumThreads(1)
    name, sc, fps, cache_dir_str, dur, in_matrix, tuned_params = task
    cache_dir = Path(cache_dir_str)
    vp, gp = generate_scenario(name, sc, cache_dir, fps=float(fps), duration_override=dur)
    gt = json.loads(gp.read_text(encoding="utf-8"))
    cal = _calib_from_gt(gt)

    cached = _extract_video_cache(vp, gt, cal)
    res_ad = _run_baseline_a(cached, gt, cal, fps=float(fps), params=None)
    res_at = _run_baseline_a(cached, gt, cal, fps=float(fps), params=tuned_params)
    res_b = _run_ours_variant(cached, gt, cal, det_stride=1, use_flux=True)

    notes = []
    if res_ad["total_tracks"] == 0:
        notes.append("A-def 0 tracks")
    if res_at["total_tracks"] == 0:
        notes.append("A-tuned 0 tracks")

    row = {
        "scenario": name,
        "fps": fps,
        "det_backend_used_for_detections": "hsv_cc (sim)",
        "gt": gt["true_count"],
        "cnt_a_def": res_ad["count"],
        "err_a_def": res_ad["err"],
        "err_pct_a_def": res_ad["err_pct"],
        "bmape_a_def": res_ad["belt_mape"],
        "omape_a_def": res_ad["obj_mape"],
        "cnt_a_tuned": res_at["count"],
        "err_a_tuned": res_at["err"],
        "err_pct_a_tuned": res_at["err_pct"],
        "bmape_a_tuned": res_at["belt_mape"],
        "omape_a_tuned": res_at["obj_mape"],
        "cnt_b": res_b["count"],
        "err_b": res_b["err"],
        "err_pct_b": res_b["err_pct"],
        "bmape_b": res_b["belt_mape"],
        "omape_b": res_b["obj_mape"],
        "idsw_b": res_b["id_switches"],
        "stop_lat_mean": res_b["stop_lat_mean"],
        "stop_lat_max": res_b["stop_lat_max"],
        "note": "; ".join(notes),
    }

    ablations: list[dict[str, Any]] = []
    if fps in (25, 10) and name in ("touching", "detector_dropout", "stop_start"):
        for label, kwargs in (
            ("B full", {"use_flux": True, "prediction_counting": True, "use_belt_odom_assoc": True}),
            ("B1 no_flux", {"use_flux": False, "prediction_counting": True, "use_belt_odom_assoc": True}),
            ("B2 no_pred_count", {"use_flux": True, "prediction_counting": False, "use_belt_odom_assoc": True}),
            ("B3 pixel_assoc", {"use_flux": True, "prediction_counting": True, "use_belt_odom_assoc": False}),
        ):
            rb = _run_ours_variant(cached, gt, cal, **kwargs)
            ablations.append({"scenario": name, "fps": fps, "variant": label, "gt": gt["true_count"], **rb})

    strides: dict[int, float] = {}
    if fps == 25 and name in ("uneven", "detector_dropout", "stop_start", "touching"):
        for st in (1, 2, 3, 5):
            strides[st] = float(_run_ours_variant(cached, gt, cal, det_stride=st, use_flux=True)["err_pct"])

    return {"row": row, "in_matrix": in_matrix, "ablations": ablations, "strides": strides, "vp": str(vp), "gp": str(gp)}


def _bench_stage_timings(sample_video: Path, cal: BeltCalibration) -> dict[str, dict[str, float]]:
    """Measure per-stage median/p95 ms on CPU for timing.md and Pareto curve."""
    cap = cv2.VideoCapture(str(sample_video))
    frames: list[np.ndarray] = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, 40)
    while len(frames) < 40:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    if not frames:
        frames = [np.full((720, 1280, 3), 80, dtype=np.uint8) for _ in range(20)]

    roi_mask = cal.roi_mask(frames[0].shape[0], frames[0].shape[1])
    motion = BeltMotionEstimator(cal)
    sm = BeltStateMachine(v_nominal=0.36)
    hsv = HsvCcDetector(roi_mask=roi_mask)
    ledger = BeltLedger(cal)
    hud = HudRenderer(cal)

    def _measure(fn: Any, n: int = 40) -> dict[str, float]:
        for _ in range(5):
            fn()
        ms = []
        for _ in range(n):
            t0 = time.perf_counter()
            fn()
            ms.append((time.perf_counter() - t0) * 1000.0)
        arr = np.asarray(ms, dtype=np.float64)
        return {"median": round(float(np.median(arr)), 2), "p95": round(float(np.percentile(arr, 95.0)), 2)}

    idx = {"i": 0}

    def _f() -> np.ndarray:
        fr = frames[idx["i"] % len(frames)]
        idx["i"] += 1
        return fr

    out: dict[str, dict[str, float]] = {}
    out["motion"] = _measure(lambda: motion.step(_f(), idx["i"] * 0.04))
    out["state"] = _measure(lambda: sm.step(idx["i"] * 0.04, 0.36, 0.9, "LK", 0.36))
    out["detect_hsv_cc"] = _measure(lambda: hsv.detect(_f()))
    sample_dets = hsv.detect(frames[0])
    out["ledger"] = _measure(lambda: ledger.step(idx["i"] * 0.04, 0.5, 0.36, "RUNNING", 0.36, dets=sample_dets))
    out["hud"] = _measure(lambda: hud.render(frames[0], 1.0, 5, "high", 0.36, "RUNNING", 0.36, ledger.entries, 25.0, {"motion": 10.0, "detect": 5.0, "total": 20.0}, []))

    for imgsz, path_str in ((640, "weights/yolo26n.onnx"), (480, "weights/yolo26n_480.onnx")):
        p = Path(path_str)
        if p.exists():
            ydet = Yolo26OnnxDetector(DetectorConfig(backend="yolo26_onnx", model_path=str(p), imgsz=imgsz))
            out[f"detect_yolo26n_{imgsz}"] = _measure(lambda d=ydet: d.detect(_f()))
    return out


def _fmt_pct(val: float | None) -> str:
    return "N/A" if val is None else f"{val:.2f}%"


def _write_markdown_reports(
    out_dir: Path,
    main_rows: list[dict[str, Any]],
    ablation_rows: list[dict[str, Any]],
    timing: dict[str, dict[str, float]],
    meta: str,
) -> None:
    lines = [
        "# Benchmark Metrics (`results/metrics.md`)",
        "",
        meta,
        "",
        "## 1. Scenario × FPS: A-default vs A-tuned vs Ours B (Belt-Frame Ledger + Flux)",
        "",
        "| Scenario | FPS | Det Backend | GT | A-def Err (%) | A-def Belt/Obj MAPE | A-tuned Err (%) | A-tuned Belt/Obj MAPE | B Count | B Err (%) | B Belt/Obj MAPE | B IDSw | Note |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in main_rows:
        lines.append(
            f"| {r['scenario']} | {r['fps']} | {r['det_backend_used_for_detections']} | {r['gt']} | "
            f"{r['err_a_def']} ({r['err_pct_a_def']:.1f}%) | {_fmt_pct(r['bmape_a_def'])} / {_fmt_pct(r['omape_a_def'])} | "
            f"{r['err_a_tuned']} ({r['err_pct_a_tuned']:.1f}%) | {_fmt_pct(r['bmape_a_tuned'])} / {_fmt_pct(r['omape_a_tuned'])} | "
            f"{r['cnt_b']} | {r['err_b']} ({r['err_pct_b']:.1f}%) | {_fmt_pct(r['bmape_b'])} / {_fmt_pct(r['omape_b'])} | {r['idsw_b']} | {r['note']} |"
        )

    lines.extend([
        "",
        "## 2. Ablations (10 FPS & 25 FPS Stress Subset, Detections: `hsv_cc (sim)`)",
        "",
        "| Scenario | FPS | Det Backend | Variant | GT | Pred | Err (%) | Obj MAPE | IDSw |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|",
    ])
    for r in ablation_rows:
        lines.append(
            f"| {r['scenario']} | {r['fps']} | hsv_cc (sim) | {r['variant']} | {r['gt']} | "
            f"{r['count']} | {r['err']} ({r['err_pct']:.1f}%) | {_fmt_pct(r['obj_mape'])} | {r['id_switches']} |"
        )
    (out_dir / "metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    t_lines = [
        "# Stage Timing (`results/timing.md`)",
        "",
        meta,
        "",
        "| Stage | Median (ms) | p95 (ms) | Notes |",
        "|---|---:|---:|---|",
    ]
    for stage, vals in timing.items():
        t_lines.append(f"| `{stage}` | {vals['median']:.2f} | {vals['p95']:.2f} | 720p CPU |")
    (out_dir / "timing.md").write_text("\n".join(t_lines) + "\n", encoding="utf-8")


def run_eval(duration_s: float | None = None, quick: bool = False, workers: int = 4) -> None:
    """Execute full evaluation suite and save Markdown, CSV, and PNG artefacts in results/."""
    t_start = time.perf_counter()
    scenarios = load_scenarios()
    out_dir = Path("results")
    dur = 20.0 if quick and duration_s is None else duration_s
    dur_tag = f"{int(dur)}s" if dur is not None else "120s"
    cache_dir = out_dir / "tmp" / f"eval_{dur_tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    tuned_cfg_path = Path("configs/baseline_tuned.yaml")
    tuned_params = yaml.safe_load(tuned_cfg_path.read_text(encoding="utf-8")) if tuned_cfg_path.exists() else None

    fps_matrix = [25, 10, 5]
    all_fps = [25, 15, 10, 5]
    jobs: list[tuple[str, dict[str, Any], int, str, float | None, bool, dict[str, Any] | None]] = []
    for name, sc in scenarios.items():
        for fps in all_fps:
            if fps == 15 and name not in ("regular", "uneven", "stop_start", "detector_dropout", "touching"):
                continue
            jobs.append((name, sc, fps, str(cache_dir), dur, fps in fps_matrix, tuned_params))

    results: list[dict[str, Any]] = []
    if workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_eval_one_job, j): j for j in jobs}
            for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                res = fut.result()
                results.append(res)
                r = res["row"]
                print(f"[{idx}/{len(jobs)}] {r['scenario']}@{r['fps']}fps: Adef={r['err_a_def']} Atuned={r['err_a_tuned']} B={r['err_b']}", flush=True)
    else:
        for idx, j in enumerate(jobs, 1):
            res = _eval_one_job(j)
            results.append(res)
            r = res["row"]
            print(f"[{idx}/{len(jobs)}] {r['scenario']}@{r['fps']}fps: Adef={r['err_a_def']} Atuned={r['err_a_tuned']} B={r['err_b']}", flush=True)

    order = {(name, fps): i for i, (name, _, fps, *_rest) in enumerate(jobs)}
    results.sort(key=lambda d: order[(d["row"]["scenario"], d["row"]["fps"])])

    curve_rows = [r["row"] for r in results]
    main_rows = [r["row"] for r in results if r["in_matrix"]]
    ablation_rows = [a for r in results for a in r["ablations"]]
    stride_errs: dict[int, list[float]] = {1: [], 2: [], 3: [], 5: []}
    for r in results:
        for st, val in r["strides"].items():
            stride_errs[st].append(val)

    ref = next(r for r in results if r["row"]["fps"] == 25)
    ref_gt = json.loads(Path(ref["gp"]).read_text(encoding="utf-8"))
    timing = _bench_stage_timings(Path(ref["vp"]), _calib_from_gt(ref_gt))

    base_non_det = timing["motion"]["median"] + timing["state"]["median"] + timing["ledger"]["median"]
    pareto_rows = [
        {
            "stride": st,
            "det_backend_used_for_detections": "hsv_cc (sim)",
            "mean_err_pct": round(float(np.mean(stride_errs[st])), 3),
            "ms_hsv": round(base_non_det + timing["detect_hsv_cc"]["median"] / st, 2),
        }
        for st in (1, 2, 3, 5)
    ]

    with (out_dir / "pareto_data.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(pareto_rows[0].keys()))
        w.writeheader()
        w.writerows(pareto_rows)

    with (out_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(main_rows[0].keys()))
        w.writeheader()
        w.writerows(main_rows)

    elapsed = time.perf_counter() - t_start
    meta = (
        f"- **Commit**: `{_git_hash()}` | **CPU**: `{_cpu_info()}` (`{os.cpu_count()}` logical cores, `workers={workers}`) | "
        f"**Python**: `{platform.python_version()}` | **Duration/clip**: `{dur or 120.0} s` | **Seeds**: fixed (`101..108`) | **Eval runtime**: `{elapsed:.1f} s`"
    )
    _write_markdown_reports(out_dir, main_rows, ablation_rows, timing, meta)
    plot_fps_robustness(curve_rows, out_dir / "fps_robustness.png")
    plot_compute_pareto(pareto_rows, out_dir / "pareto.png")
    plot_summary_table(main_rows, timing, out_dir / "summary_table.png")
    print(f"Eval finished in {elapsed:.1f} s -> saved results/metrics.md, results/metrics.csv, results/timing.md, results/*.png")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.run_eval")
    parser.add_argument("--all", action="store_true", help="Run full 120s benchmark matrix")
    parser.add_argument("--quick", action="store_true", help="Run quick 20s benchmark matrix")
    parser.add_argument("--duration", type=float, default=None, help="Override clip duration (s)")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes")
    args = parser.parse_args(argv)
    run_eval(duration_s=args.duration, quick=(args.quick and not args.all), workers=max(1, args.workers))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
