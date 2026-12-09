"""Belt-frame object ledger: association, confirmation, ghost expiry, and prediction counting."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from scipy.optimize import linear_sum_assignment

from beltcount.belt_state import BeltState
from beltcount.calib import BeltCalibration
from beltcount.config import LedgerConfig
from beltcount.detectors.base import Det


@dataclass
class LedgerEntry:
    """Tracked object anchored in conveyor-belt coordinates b = X_img - S(t)."""

    id: int
    cls: int
    b: float
    y: float
    len_m: float
    bbox: tuple[float, float, float, float]
    bbox_belt_x: float
    first_t: float
    last_seen_t: float
    prev_X: float
    X_pred: float
    hits: int = 1
    miss: int = 0
    miss_streak: int = 0
    running_unseen_s: float = 0.0
    confirmed: bool = False
    counted: bool = False
    crossed_pending: bool = False
    split: bool = False
    state: Literal["tentative", "confirmed", "lost", "archived"] = "tentative"
    v_hist: deque[tuple[float, float, float]] = field(default_factory=lambda: deque(maxlen=64))
    v_obj: float | None = None
    slip: float | None = None
    slip_dur_s: float = 0.0
    slip_active: bool = False


@dataclass
class LedgerOutput:
    """Per-frame output of BeltLedger."""

    count: int
    active_tracks: list[LedgerEntry]
    L_nominal_m: float
    events: list[dict[str, Any]] = field(default_factory=list)


def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Compute IoU between two (x1, y1, x2, y2) bounding boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 1e-9 else 0.0


class BeltLedger:
    """Maintains object identities in belt frame b = X_img - S(t) and counts line crossings."""

    def __init__(
        self,
        calib: BeltCalibration,
        cfg: LedgerConfig | None = None,
        det_stride: int = 1,
        prediction_counting: bool = True,
        use_belt_odom_assoc: bool = True,
    ) -> None:
        self.calib = calib
        self.cfg = cfg or LedgerConfig()
        self.det_stride = max(1, int(det_stride))
        self.prediction_counting = bool(prediction_counting)
        self.use_belt_odom_assoc = bool(use_belt_odom_assoc)
        self.confirm_m = self.cfg.confirm_hits if self.det_stride == 1 else self.cfg.confirm_hits_stride

        self.entries: list[LedgerEntry] = []
        self.archived: list[LedgerEntry] = []
        self._next_id: int = 1
        self.count: int = 0
        self._prev_t: float | None = None
        self._prev_det_t: float | None = None
        self._det_dt: float = 0.04
        self._counted_cache: list[tuple[float, int, float]] = []  # (b, cls, t)
        self._length_samples: deque[float] = deque(maxlen=100)
        x_min, x_max, _, _ = self.calib.roi_belt_bounds()
        self._roi_x_min = x_min
        self._roi_x_max = x_max

    @property
    def L_nominal_m(self) -> float:
        """Return configured or online-median nominal object X length."""
        if self.calib.L_nominal_m is not None and self.calib.L_nominal_m > 0:
            return float(self.calib.L_nominal_m)
        if len(self._length_samples) >= 3:
            return float(np.median(self._length_samples))
        return 0.10

    def _det_metrics(self, det: Det, S: float) -> tuple[float, float, float, float]:
        """Map Det bottom-centre and bottom-edge span to (b_det, X_img, Y_img, len_X)."""
        pts_px = np.array(
            [
                [det.bottom_center[0], det.bottom_center[1]],
                [det.x1, det.y2],
                [det.x2, det.y2],
            ],
            dtype=np.float64,
        )
        belt_pts = self.calib.pixel_to_belt(pts_px)
        x_img, y_img = float(belt_pts[0, 0]), float(belt_pts[0, 1])
        len_x = max(0.02, abs(float(belt_pts[2, 0] - belt_pts[1, 0])))
        return x_img - S, x_img, y_img, len_x

    def _shift_bbox(self, entry: LedgerEntry, X_pred: float) -> tuple[float, float, float, float]:
        """Predict pixel bounding box shifted by belt travel since last match."""
        pts_m = np.array([[entry.bbox_belt_x, entry.y], [X_pred, entry.y]], dtype=np.float64)
        px = self.calib.belt_to_pixel(pts_m)
        dx, dy = float(px[1, 0] - px[0, 0]), float(px[1, 1] - px[0, 1])
        x1, y1, x2, y2 = entry.bbox
        return (x1 + dx, y1 + dy, x2 + dx, y2 + dy)

    def _associate(
        self,
        dets: list[Det],
        det_info: list[tuple[float, float, float, float]],
        S: float,
    ) -> tuple[list[tuple[int, int]], set[int], set[int]]:
        """Run gated Hungarian matching in belt coordinates."""
        if not self.entries or not dets:
            return [], set(), set()

        L_nom = self.L_nominal_m
        sigma_b = max(self.cfg.sigma_b_ratio * L_nom, 0.01)
        b_mult = 0.75 if self._det_dt >= 0.14 else self.cfg.gate_b_ratio
        gate_b = max(b_mult * L_nom, self.cfg.gate_b_min_m)
        gate_y = max(self.cfg.gate_y_ratio * self.calib.W_obj_m, 0.04)

        n_tr, n_det = len(self.entries), len(dets)
        INF = 1e6
        cost = np.full((n_tr, n_det), INF, dtype=np.float64)
        shifted_boxes = (
            [self._shift_bbox(e, e.b + S) for e in self.entries]
            if self.use_belt_odom_assoc
            else [e.bbox for e in self.entries]
        )

        for i, entry in enumerate(self.entries):
            for j, det in enumerate(dets):
                b_det, x_det, y_det, _ = det_info[j]
                db = abs(b_det - entry.b) if self.use_belt_odom_assoc else abs(x_det - entry.bbox_belt_x)
                dy = abs(y_det - entry.y)
                if db >= gate_b or dy >= gate_y:
                    continue
                iou = _bbox_iou((det.x1, det.y1, det.x2, det.y2), shifted_boxes[i])
                cls_pen = 0.0 if det.cls == entry.cls else 1.0
                cost[i, j] = db / sigma_b + self.cfg.lambda_iou * (1.0 - iou) + self.cfg.mu_cls * cls_pen

        r_idx, c_idx = linear_sum_assignment(cost)
        matches: list[tuple[int, int]] = []
        matched_tr: set[int] = set()
        matched_det: set[int] = set()
        for r, c in zip(r_idx, c_idx):
            if cost[r, c] < INF * 0.5:
                matches.append((int(r), int(c)))
                matched_tr.add(int(r))
                matched_det.add(int(c))
        return matches, matched_tr, matched_det

    def _update_matched(
        self, entry: LedgerEntry, det: Det, info: tuple[float, float, float, float], t: float, S: float
    ) -> None:
        """Update matched ledger entry state and confirmation counter."""
        b_det, x_img, y_img, len_x = info
        entry.b = 0.65 * b_det + 0.35 * entry.b
        entry.y = 0.65 * y_img + 0.35 * entry.y
        entry.len_m = 0.5 * len_x + 0.5 * entry.len_m
        entry.bbox = (det.x1, det.y1, det.x2, det.y2)
        entry.bbox_belt_x = x_img
        entry.last_seen_t = t
        entry.hits += 1
        entry.miss_streak = 0
        entry.running_unseen_s = 0.0
        entry.split = entry.split or det.split
        entry.v_hist.append((t, x_img, S))
        border = min(0.08, 0.15 * max(self._roi_x_max - self._roi_x_min, 0.2))
        if (
            not det.split
            and (self._roi_x_min + border <= x_img <= self._roi_x_max - border)
            and 0.45 * self.calib.L_nominal_m < len_x < 1.8 * self.L_nominal_m
        ):
            self._length_samples.append(len_x)
        if not entry.confirmed and entry.hits >= self.confirm_m:
            entry.confirmed = True
            entry.state = "confirmed"

    def _update_speed_and_slip(
        self,
        entry: LedgerEntry,
        t: float,
        dt: float,
        v_belt: float,
        belt_state: BeltState,
        v_nom: float,
        events: list[dict[str, Any]],
    ) -> None:
        """Estimate windowed OLS object speed v_obj and detect sustained belt slip."""
        if belt_state == "STOPPED":
            entry.v_hist.clear()
            entry.v_obj = None
            entry.slip = 0.0
            entry.slip_dur_s = 0.0
            entry.slip_active = False
            return
        if len(entry.v_hist) < self.cfg.speed_min_samples:
            return
        hist = list(entry.v_hist)
        cutoff = t - self.cfg.speed_window_s
        win = [p for p in hist if p[0] >= cutoff]
        if len(win) < self.cfg.speed_min_samples:
            win = hist[-self.cfg.speed_min_samples :]
        if (win[-1][0] - win[0][0]) < min(self.cfg.speed_window_s * 0.6, 0.25):
            return

        arr = np.asarray(win, dtype=np.float64)
        ts, xs, ss = arr[:, 0], arr[:, 1], arr[:, 2]
        tc = ts - ts.mean()
        denom = float(np.dot(tc, tc))
        if denom <= 1e-6:
            return
        v_obj = float(np.dot(tc, xs - xs.mean()) / denom)
        v_belt_win = float(np.dot(tc, ss - ss.mean()) / denom)
        slip = v_obj - v_belt_win
        entry.v_obj = v_obj
        entry.slip = slip

        if belt_state == "RUNNING" and abs(slip) > self.cfg.slip_ratio * max(v_nom, 0.05):
            entry.slip_dur_s += dt
            if entry.slip_dur_s >= self.cfg.slip_dur_s and not entry.slip_active:
                entry.slip_active = True
                events.append(
                    {
                        "t": t,
                        "type": "SLIP",
                        "id": entry.id,
                        "count": self.count,
                        "v_obj": v_obj,
                        "v_belt": v_belt,
                        "conf": "high" if entry.confirmed else "med",
                        "slip": round(slip, 4),
                    }
                )
        else:
            entry.slip_dur_s = 0.0
            entry.slip_active = False

    def _is_deduped(self, b_val: float, cls_id: int, t: float) -> bool:
        """Return True if a same-class counted entry within 0.55*L_nom was counted recently."""
        self._counted_cache = [c for c in self._counted_cache if (t - c[2]) <= 4.0]
        tol = 0.55 * self.L_nominal_m
        return any(c_cls == cls_id and abs(b_val - c_b) <= tol for c_b, c_cls, _ in self._counted_cache)

    def _record_counted(self, b_val: float, cls_id: int, t: float) -> None:
        self._counted_cache.append((b_val, cls_id, t))

    def _process_crossings(
        self,
        entry: LedgerEntry,
        X_pred: float,
        t: float,
        v_belt: float,
        belt_state: BeltState,
        events: list[dict[str, Any]],
        eff_ghost_s: float,
        was_matched: bool = True,
    ) -> None:
        """Evaluate prediction-driven forward and reverse line crossings."""
        x_c = self.calib.count_line_X
        if belt_state == "STOPPED":
            return
        if not self.prediction_counting and not was_matched:
            return

        if entry.prev_X < x_c <= X_pred:
            if entry.confirmed:
                if not entry.counted and entry.running_unseen_s <= eff_ghost_s:
                    if self._is_deduped(entry.b, entry.cls, t):
                        entry.counted = True
                        entry.crossed_pending = False
                    else:
                        entry.counted = True
                        entry.crossed_pending = False
                        self.count += 1
                        self._record_counted(entry.b, entry.cls, t)
                        events.append(
                            {
                                "t": t,
                                "type": "COUNT",
                                "id": entry.id,
                                "count": self.count,
                                "v_obj": entry.v_obj if entry.v_obj is not None else v_belt,
                                "v_belt": v_belt,
                                "conf": "high" if not entry.split else "med",
                            }
                        )
            else:
                entry.crossed_pending = True

        elif entry.crossed_pending and entry.confirmed and not entry.counted and X_pred >= x_c:
            if entry.running_unseen_s <= eff_ghost_s:
                if self._is_deduped(entry.b, entry.cls, t):
                    entry.counted = True
                    entry.crossed_pending = False
                else:
                    entry.counted = True
                    entry.crossed_pending = False
                    self.count += 1
                    self._record_counted(entry.b, entry.cls, t)
                    events.append(
                        {
                            "t": t,
                            "type": "COUNT",
                            "id": entry.id,
                            "count": self.count,
                            "v_obj": entry.v_obj if entry.v_obj is not None else v_belt,
                            "v_belt": v_belt,
                            "conf": "med",
                        }
                    )

        if belt_state == "REVERSED" and entry.prev_X >= x_c > X_pred:
            entry.crossed_pending = False
            if entry.counted:
                if self.cfg.net_count:
                    self.count = max(0, self.count - 1)
                entry.counted = False
                tol = 0.65 * self.L_nominal_m
                self._counted_cache = [c for c in self._counted_cache if not (c[1] == entry.cls and abs(entry.b - c[0]) <= tol)]
                events.append(
                    {
                        "t": t,
                        "type": "CROSS_REV",
                        "id": entry.id,
                        "count": self.count,
                        "v_obj": entry.v_obj if entry.v_obj is not None else v_belt,
                        "v_belt": v_belt,
                        "conf": "high",
                    }
                )

    def _spawn_new_entries(
        self,
        dets: list[Det],
        det_info: list[tuple[float, float, float, float]],
        matched_det: set[int],
        matched_tr: set[int],
        t: float,
        S: float,
    ) -> None:
        """Create tentative ledger entries for unmatched detections above tau_new."""
        for j, det in enumerate(dets):
            if j in matched_det or det.conf < self.cfg.tau_new:
                continue
            b_det, x_img, y_img, len_x = det_info[j]
            border = min(0.08, 0.15 * max(self._roi_x_max - self._roi_x_min, 0.2))
            if (
                not det.split
                and (self._roi_x_min + border <= x_img <= self._roi_x_max - border)
                and 0.45 * self.calib.L_nominal_m < len_x < 1.8 * self.L_nominal_m
            ):
                self._length_samples.append(len_x)
            new_e = LedgerEntry(
                id=self._next_id,
                cls=det.cls,
                b=b_det,
                y=y_img,
                len_m=len_x,
                bbox=(det.x1, det.y1, det.x2, det.y2),
                bbox_belt_x=x_img,
                first_t=t,
                last_seen_t=t,
                prev_X=x_img,
                X_pred=x_img,
                split=det.split,
            )
            new_e.v_hist.append((t, x_img, S))
            if self.confirm_m <= 1:
                new_e.confirmed = True
                new_e.state = "confirmed"
            self._next_id += 1
            self.entries.append(new_e)
            matched_tr.add(len(self.entries) - 1)

    def step(
        self,
        t: float,
        S: float,
        v_belt: float,
        belt_state: BeltState,
        v_nom: float,
        dets: list[Det] | None = None,
        did_detect: bool = True,
    ) -> LedgerOutput:
        """Advance ledger one frame, associating detections if did_detect else predicting via S(t)."""
        dt = max(0.0, t - self._prev_t) if self._prev_t is not None else 0.0
        self._prev_t = t
        events: list[dict[str, Any]] = []
        dets = dets or []
        is_stopped = belt_state == "STOPPED"

        matched_tr: set[int] = set()
        if did_detect:
            if self._prev_det_t is not None and t > self._prev_det_t:
                self._det_dt = 0.5 * (t - self._prev_det_t) + 0.5 * self._det_dt
            self._prev_det_t = t
            self.confirm_m = (
                self.cfg.confirm_hits_stride
                if (self.det_stride > 1 or self._det_dt >= 0.14)
                else self.cfg.confirm_hits
            )
            det_info = [self._det_metrics(d, S) for d in dets]
            matches, matched_tr, matched_det = self._associate(dets, det_info, S)
            for tr_i, det_j in matches:
                entry = self.entries[tr_i]
                self._update_matched(entry, dets[det_j], det_info[det_j], t, S)
                self._update_speed_and_slip(entry, t, dt, v_belt, belt_state, v_nom, events)
            for idx, entry in enumerate(self.entries):
                if idx not in matched_tr:
                    entry.miss += 1
                    entry.miss_streak += 1
            self._spawn_new_entries(dets, det_info, matched_det, matched_tr, t, S)

        eff_ghost_s = max(self.cfg.ghost_s, 10.0 * self._det_dt)
        kept: list[LedgerEntry] = []
        for idx, entry in enumerate(self.entries):
            was_matched = idx in matched_tr
            if not was_matched and not is_stopped:
                entry.running_unseen_s += dt
            X_pred = entry.b + S if self.use_belt_odom_assoc else entry.bbox_belt_x
            entry.X_pred = X_pred
            self._process_crossings(entry, X_pred, t, v_belt, belt_state, events, eff_ghost_s=eff_ghost_s, was_matched=was_matched)
            if not is_stopped:
                entry.prev_X = X_pred
            if not entry.confirmed and did_detect and entry.miss_streak > 1:
                continue
            if not was_matched and entry.running_unseen_s > eff_ghost_s:
                if entry.counted:
                    entry.state = "lost"
                    self.archived.append(entry)
                continue
            if X_pred > self._roi_x_max + self.cfg.exit_margin_m:
                entry.state = "archived"
                self.archived.append(entry)
                continue
            kept.append(entry)

        self.entries = kept
        return LedgerOutput(count=self.count, active_tracks=list(self.entries), L_nominal_m=self.L_nominal_m, events=events)
