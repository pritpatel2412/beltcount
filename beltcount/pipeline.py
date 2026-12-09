"""End-to-end beltcount pipeline: capture, motion, state, detector, ledger, HUD, outputs."""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from beltcount.analytics import BeltAnalytics
from beltcount.belt_motion import BeltMotionEstimator
from beltcount.belt_state import BeltStateMachine
from beltcount.calib import BeltCalibration
from beltcount.capture import FrameCapture
from beltcount.config import AppConfig
from beltcount.detectors import create_detector
from beltcount.events import BeltEvent, EventWriter
from beltcount.flux import FluxCounter, split_touching_dets
from beltcount.hud import HudRenderer
from beltcount.ledger import BeltLedger
from beltcount.reconcile import CountReconciler


class _AnnotatedWriter:
    """Write annotated HUD video via ffmpeg libx264 CRF 28, falling back to OpenCV."""

    def __init__(self, path: Path, width: int, height: int, fps: float) -> None:
        self._proc: subprocess.Popen[bytes] | None = None
        self._cv: cv2.VideoWriter | None = None
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is not None:
            cmd = [
                ffmpeg_bin, "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", f"{fps:g}", "-i", "-",
                "-c:v", "libx264", "-crf", "28", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-an", str(path),
            ]
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        else:
            self._cv = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    def write(self, frame: np.ndarray) -> None:
        if self._proc is not None and self._proc.stdin is not None:
            self._proc.stdin.write(frame.tobytes())
        elif self._cv is not None:
            self._cv.write(frame)

    def close(self) -> None:
        if self._proc is not None:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
            self._proc.wait()
        if self._cv is not None:
            self._cv.release()


def _stats_ms(values: list[float]) -> dict[str, float]:
    if not values:
        return {"median": 0.0, "p95": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {"median": round(float(np.median(arr)), 3), "p95": round(float(np.percentile(arr, 95.0)), 3)}


def _emit_events(
    writer: EventWriter,
    raw_events: list[dict[str, Any]],
    frame_idx: int,
    t: float,
    v_belt: float,
    count: int,
    flags: list[str],
    prev_flags: set[str],
) -> set[str]:
    for ev in raw_events:
        extra = {k: v for k, v in ev.items() if k not in {"t", "type", "id", "count", "v_obj", "v_belt", "conf"}}
        writer.emit(
            BeltEvent(
                t=float(ev["t"]),
                type=ev["type"],
                count=int(ev["count"]),
                v_belt=float(ev["v_belt"]),
                conf=ev["conf"],
                frame=frame_idx,
                id=ev.get("id"),
                v_obj=ev.get("v_obj"),
                extra=extra or None,
            )
        )
    cur_flags = set(flags)
    for fl in sorted(cur_flags - prev_flags):
        writer.emit(BeltEvent(t=t, type="FLAG", count=count, v_belt=v_belt, conf="med", frame=frame_idx, extra={"flag": fl}))
    return cur_flags


def _build_summary(
    video: str | int,
    run_dir: Path,
    n_frames: int,
    last_t: float,
    final_count: int,
    ledger_count: int,
    flux_count: int,
    count_conf: str,
    expected: int | None,
    running_vs: list[float],
    stops: list[tuple[float, float]],
    ms_hist: dict[str, list[float]],
    flags_counts: dict[str, int],
    analytics: dict[str, Any],
    cfg: AppConfig,
) -> dict[str, Any]:
    tot_stats = _stats_ms(ms_hist["total"])
    return {
        "video": str(video),
        "run_dir": str(run_dir),
        "frames": n_frames,
        "duration_s": round(last_t, 3),
        "final_count": final_count,
        "ledger_count": ledger_count,
        "flux_count": flux_count,
        "count_conf": count_conf,
        "expected": expected,
        "shortfall": (final_count - expected) if expected is not None else None,
        "v_belt_mean_running": round(float(np.mean(running_vs)), 4) if running_vs else 0.0,
        "stops": [{"t_start": round(a, 3), "t_end": round(b, 3), "duration_s": round(b - a, 3)} for a, b in stops],
        "analytics": analytics,
        "stage_ms": {k: _stats_ms(v) for k, v in ms_hist.items()},
        "end_to_end_fps": round(1000.0 / max(tot_stats["median"], 1e-3), 2),
        "flags_counts": flags_counts,
        "config": asdict(cfg),
    }


def _infer_source_kind(video: str | int, explicit: str | None) -> str:
    """Resolve SIM or REAL HUD badge from --source-kind or video path."""
    if explicit:
        return explicit.strip().upper()
    s = str(video).lower()
    if any(tok in s for tok in ("samples/sim", "samples\\sim", "_sim", "eval_120s", "hud_sim")):
        return "SIM"
    if Path(s).name.startswith(("regular", "uneven", "touching", "ramp", "stop_start", "reverse", "light", "detector_dropout", "phantom")):
        return "SIM"
    return "REAL"


def run_pipeline(
    video: str | int,
    cfg: AppConfig,
    fps_cap: float | None = None,
    expected: int | None = None,
    source_kind: str | None = None,
) -> dict[str, Any]:
    """Execute full beltcount pipeline and persist annotated video, CSV, JSONL, and summary."""
    cal = BeltCalibration.from_config(cfg.calib)
    ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    run_dir = Path(cfg.output.out_dir) / f"run_{ts_tag}"
    run_dir.mkdir(parents=True, exist_ok=True)

    cap = FrameCapture(
        video,
        max_width=cfg.preprocess.max_width,
        max_height=cfg.preprocess.max_height,
        fps_hint=cfg.calib.fps_hint,
        fps_cap=fps_cap,
    )
    motion = BeltMotionEstimator(cal, cfg.motion, cfg.preprocess)
    state_machine = BeltStateMachine(cfg.state, v_nominal=cfg.calib.v_nominal_mps)
    ledger = BeltLedger(cal, cfg.ledger, det_stride=cfg.detector.det_stride)
    flux = FluxCounter(cal, cfg.flux) if cfg.flux.enable_flux else None
    reconciler = CountReconciler(cfg.ledger.split_ratio) if cfg.flux.enable_flux else None
    analytics = BeltAnalytics(expected=expected)
    hud = HudRenderer(cal, expected=expected, source_kind=_infer_source_kind(video, source_kind))

    detector = None
    writer_mp4: _AnnotatedWriter | None = None
    ms_hist: dict[str, list[float]] = {"motion": [], "detect": [], "ledger": [], "hud": [], "total": []}
    flags_counts: dict[str, int] = {}
    prev_flags: set[str] = set()
    running_vs: list[float] = []
    last_v_hint: float | None = None
    final_count = 0
    ledger_count = 0
    flux_count = 0
    count_conf = "high"
    stopped_since_t: float | None = None
    reconciled_until_t: float = -1.0
    last_t = 0.0
    n_frames = 0

    csv_fp = (run_dir / "per_frame.csv").open("w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_fp)
    csv_writer.writerow(["frame", "t", "v_belt", "S", "state", "count", "n_tracks", "ms_motion", "ms_detect", "ms_ledger", "ms_hud", "ms_total"])

    with cap, EventWriter(run_dir / "events.jsonl") as ev_writer:
        try:
            for pkt in cap:
                t_frame0 = time.perf_counter()
                frame, t, f_idx = pkt.frame, pkt.t, pkt.frame_idx
                if detector is None:
                    roi_mask = cal.roi_mask(frame.shape[0], frame.shape[1])
                    detector = create_detector(cfg.detector, roi_mask=roi_mask)
                    if cfg.output.save_video:
                        out_fps = fps_cap if fps_cap else cap.source_fps
                        writer_mp4 = _AnnotatedWriter(run_dir / "annotated.mp4", frame.shape[1], frame.shape[0], out_fps)

                t0 = time.perf_counter()
                mo = motion.step(frame, t, ledger_v_hint=last_v_hint)
                ms_motion = (time.perf_counter() - t0) * 1000.0

                so = state_machine.step(t, mo.v_belt, mo.conf, mo.source, v_raw=mo.v_raw)
                raw_events: list[dict[str, Any]] = []
                if so.transition is not None:
                    raw_events.append({
                        "t": t, "type": "STATE", "count": final_count, "v_belt": mo.v_belt, "conf": "high",
                        "state": so.transition.new_state, "prev_state": so.transition.prev_state,
                        "prev_duration_s": round(so.transition.prev_duration_s, 3),
                    })

                did_detect = (f_idx % max(1, cfg.detector.det_stride)) == 0
                t1 = time.perf_counter()
                raw_dets = detector.detect(frame) if did_detect else []
                ms_detect = (time.perf_counter() - t1) * 1000.0

                t2 = time.perf_counter()
                dets = (
                    split_touching_dets(raw_dets, cal, ledger.L_nominal_m, cfg.ledger.split_ratio)
                    if (did_detect and cfg.flux.enable_splitter)
                    else raw_dets
                )
                lo = ledger.step(t, mo.S, mo.v_belt, so.state, so.v_nom, dets=dets, did_detect=did_detect)
                ledger_count = lo.count
                raw_events.extend(lo.events)
                prev_final = final_count
                if flux is not None and reconciler is not None:
                    fo = flux.step(t, mo.S, mo.dS, so.state, raw_dets, lo.L_nominal_m, did_detect=did_detect)
                    reconciler.record_ledger_events(lo.events)
                    rr = reconciler.step(lo.count, fo.flux_count, fo.closed_run, lo.L_nominal_m, t, mo.v_belt)
                    flux_count = fo.flux_count
                    final_count = rr.reconciled_count
                    count_conf = rr.count_conf
                    if rr.event is not None:
                        raw_events.append(rr.event)
                else:
                    final_count = lo.count
                ms_ledger = (time.perf_counter() - t2) * 1000.0

                an_snap = analytics.step(t, mo.S, so.state, final_count, new_count_events=max(0, final_count - prev_final))
                frame_flags = list(mo.flags)
                if any(tr.split for tr in lo.active_tracks):
                    frame_flags.append("SPLIT")
                if flux is not None and reconciler is not None and rr.event is not None:
                    reconciled_until_t = max(reconciled_until_t, t + 1.5)
                if an_snap.order_alert == "OVERAGE":
                    frame_flags.append("OVERAGE")
                for fl in frame_flags:
                    flags_counts[fl] = flags_counts.get(fl, 0) + 1
                prev_flags = _emit_events(ev_writer, raw_events, f_idx, t, mo.v_belt, final_count, frame_flags, prev_flags)

                if so.state == "STOPPED":
                    if stopped_since_t is None:
                        stopped_since_t = t
                    stopped_s = max(0.0, t - stopped_since_t)
                else:
                    stopped_since_t = None
                    stopped_s = 0.0

                hud_flags = list(frame_flags)
                if t <= reconciled_until_t:
                    hud_flags.append("RECONCILED")
                is_end = cap.total_frames > 0 and (f_idx + 1 >= cap.total_frames)

                conf_vs = [tr.v_obj for tr in lo.active_tracks if tr.confirmed and tr.v_obj is not None]
                last_v_hint = float(np.median(conf_vs)) if conf_vs else None
                if so.state == "RUNNING":
                    running_vs.append(mo.v_belt)

                t3 = time.perf_counter()
                stage_cur = {"motion": ms_motion, "detect": ms_detect, "ledger": ms_ledger, "total": (time.perf_counter() - t_frame0) * 1000.0}
                fps_est = 1000.0 / max(stage_cur["total"], 1e-3)
                annotated = hud.render(
                    frame, t, final_count, count_conf, mo.v_belt, so.state, so.v_nom,
                    lo.active_tracks, fps_est, stage_cur, hud_flags, analytics=an_snap,
                    stopped_s=stopped_s, is_end=is_end,
                )
                ms_hud = (time.perf_counter() - t3) * 1000.0
                ms_total = (time.perf_counter() - t_frame0) * 1000.0

                if writer_mp4 is not None:
                    writer_mp4.write(annotated)
                if not cfg.output.headless:
                    cv2.imshow("beltcount", annotated)
                    if (cv2.waitKey(1) & 0xFF) == 27:
                        break

                csv_writer.writerow([
                    f_idx, f"{t:.4f}", f"{mo.v_belt:.4f}", f"{mo.S:.5f}", so.state,
                    final_count, len(lo.active_tracks),
                    f"{ms_motion:.2f}", f"{ms_detect:.2f}", f"{ms_ledger:.2f}", f"{ms_hud:.2f}", f"{ms_total:.2f}",
                ])
                ms_hist["motion"].append(ms_motion)
                ms_hist["detect"].append(ms_detect)
                ms_hist["ledger"].append(ms_ledger)
                ms_hist["hud"].append(ms_hud)
                ms_hist["total"].append(ms_total)
                last_t = t
                n_frames += 1
        finally:
            if flux is not None and reconciler is not None:
                end_run = flux.flush(ledger.L_nominal_m)
                if end_run is not None:
                    rr = reconciler.step(ledger_count, flux.flux_count, end_run, ledger.L_nominal_m, last_t, 0.0)
                    flux_count = flux.flux_count
                    final_count = rr.reconciled_count
                    count_conf = rr.count_conf
                    if rr.event is not None:
                        _emit_events(ev_writer, [rr.event], n_frames, last_t, 0.0, final_count, [], prev_flags)
            an_summary = analytics.summarize(final_count, state_machine.stops)
            if an_summary["order_alert"] in ("SHORTFALL", "OVERAGE"):
                ev_writer.emit(
                    BeltEvent(
                        t=last_t, type="FLAG", count=final_count, v_belt=0.0, conf=count_conf, frame=n_frames,
                        extra={"flag": an_summary["order_alert"], "expected": expected, "delta": an_summary["delta"]},
                    )
                )
            if writer_mp4 is not None:
                writer_mp4.close()
            if not cfg.output.headless:
                cv2.destroyAllWindows()
            csv_fp.close()

    summary = _build_summary(
        video, run_dir, n_frames, last_t, final_count, ledger_count, flux_count, count_conf,
        expected, running_vs, state_machine.stops, ms_hist, flags_counts, an_summary, cfg,
    )
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
