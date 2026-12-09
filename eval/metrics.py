"""Benchmark metrics per 03_EVAL_AND_BENCHMARKS.md §1."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def _bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 1e-9 else 0.0


def compute_count_error(n_pred: int, n_gt: int) -> tuple[int, float]:
    """Return absolute count error and percentage error."""
    err = abs(int(n_pred) - int(n_gt))
    pct = 100.0 * err / max(int(n_gt), 1)
    return err, round(pct, 2)


def compute_timed_pr(
    pred_times: Sequence[float],
    gt_times: Sequence[float],
    tol_s: float = 0.5,
) -> tuple[float, float]:
    """Match predicted crossing timestamps to GT within +/-tol_s -> (precision, recall)."""
    if not pred_times and not gt_times:
        return 1.0, 1.0
    if not pred_times or not gt_times:
        return 0.0, 0.0

    used_gt: set[int] = set()
    tp = 0
    for tp_val in sorted(pred_times):
        best_idx = -1
        best_dt = tol_s + 1e-9
        for j, tg_val in enumerate(gt_times):
            if j in used_gt:
                continue
            dt = abs(tp_val - tg_val)
            if dt <= tol_s and dt < best_dt:
                best_dt = dt
                best_idx = j
        if best_idx >= 0:
            used_gt.add(best_idx)
            tp += 1

    prec = tp / len(pred_times)
    rec = tp / len(gt_times)
    return round(prec, 4), round(rec, 4)


def compute_belt_speed_mape(ts: Sequence[float], v_pred: Sequence[float], v_gt: Sequence[float]) -> float:
    """Compute steady-state belt speed MAPE (%), excluding +/-0.5 s around speed transitions and stops."""
    t_arr = np.asarray(ts, dtype=np.float64)
    vp = np.asarray(v_pred, dtype=np.float64)
    vg = np.asarray(v_gt, dtype=np.float64)
    if len(t_arr) < 3:
        return 0.0
    dv = np.abs(np.diff(vg, prepend=vg[0])) > 0.02
    near_trans = np.zeros(len(t_arr), dtype=bool)
    for tr_t in t_arr[dv]:
        near_trans |= np.abs(t_arr - tr_t) <= 0.5
    steady = (t_arr >= 0.5) & (np.abs(vg) > 0.05) & (~near_trans)
    if not np.any(steady):
        steady = np.abs(vg) > 0.05
    if not np.any(steady):
        return 0.0
    return round(float(np.mean(np.abs(vp[steady] - vg[steady]) / np.abs(vg[steady])) * 100.0), 3)


def compute_stop_latencies(
    ts: Sequence[float],
    states_pred: Sequence[str],
    gt_stops: Sequence[Sequence[float]],
) -> list[float]:
    """Return detection delay (t_detected - t_true) for each GT stop interval."""
    latencies: list[float] = []
    for t_start, t_end in gt_stops:
        for t_now, st in zip(ts, states_pred):
            if t_now >= t_start and t_now <= t_end + 1.0 and st == "STOPPED":
                latencies.append(round(float(t_now - t_start), 4))
                break
    return latencies


def compute_object_speed_mape(
    count_events: Sequence[dict[str, Any]],
    gt_objects: Sequence[dict[str, Any]],
    tol_s: float = 0.6,
) -> float | None:
    """Match predicted crossing events to GT forward crossings and compute v_obj MAPE (%).

    Returns None when no valid predicted crossing events exist (undefined).
    """
    gt_crossings = [
        (float(c["t"]), float(c["v_obj"]))
        for obj in gt_objects
        for c in obj.get("crossings", [])
        if int(c.get("dir", 1)) == 1 and abs(float(c.get("v_obj", 0.0))) > 0.05
    ]
    if not count_events or not gt_crossings:
        return None
    errs: list[float] = []
    used: set[int] = set()
    for ev in count_events:
        if ev.get("v_obj") is None:
            continue
        t_ev, v_ev = float(ev["t"]), float(ev["v_obj"])
        best_j, best_dt = -1, tol_s + 1e-9
        for j, (tg, _) in enumerate(gt_crossings):
            if j in used:
                continue
            dt = abs(t_ev - tg)
            if dt <= tol_s and dt < best_dt:
                best_dt, best_j = dt, j
        if best_j >= 0:
            used.add(best_j)
            v_gt = gt_crossings[best_j][1]
            errs.append(abs(v_ev - v_gt) / abs(v_gt) * 100.0)
    return round(float(np.mean(errs)), 3) if errs else None


def compute_id_switches(
    pred_tracks_per_frame: Sequence[Sequence[tuple[int, Sequence[float]]]],
    gt_frames: Sequence[dict[str, Any]],
    iou_thresh: float = 0.3,
    exclude_split_relabels: bool = True,
) -> int:
    """Count identity switches against visible non-dropped GT objects across frames.

    For each visible GT box, find the highest-IoU predicted track (>= iou_thresh).
    An ID switch occurs when that GT object's matched predicted ID changes across
    frames. When exclude_split_relabels=True, relabels within touching clusters
    (multiple GT objects overlapping the same pixel neighborhood) are excluded.
    """
    last_pred_for_gt: dict[int, int] = {}
    switches = 0
    for pred_tracks, gt_fr in zip(pred_tracks_per_frame, gt_frames):
        gt_objs = [o for o in gt_fr.get("objects", []) if not o.get("dropped", False)]
        if not pred_tracks or not gt_objs:
            continue
        for go in gt_objs:
            gt_id = int(go["id"])
            gt_box = go["bbox"]
            best_tid = None
            best_iou = iou_thresh
            for tid, pbox in pred_tracks:
                iou = _bbox_iou(gt_box, pbox)
                if iou >= best_iou:
                    best_iou = iou
                    best_tid = tid
            if best_tid is not None:
                prev = last_pred_for_gt.get(gt_id)
                if prev is not None and prev != best_tid:
                    if exclude_split_relabels and any(
                        int(other["id"]) != gt_id and _bbox_iou(gt_box, other["bbox"]) > 0.05
                        for other in gt_objs
                    ):
                        last_pred_for_gt[gt_id] = best_tid
                        continue
                    switches += 1
                last_pred_for_gt[gt_id] = best_tid
    return switches
