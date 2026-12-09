"""Touching-object splitter and independent count-line flux counter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from beltcount.belt_state import BeltState
from beltcount.calib import BeltCalibration
from beltcount.config import FluxConfig
from beltcount.detectors.base import Det


def det_belt_x_span(det: Det, calib: BeltCalibration) -> tuple[float, float, float]:
    """Return (x_left_m, x_right_m, len_x_m) along belt axis for a pixel detection."""
    pts_px = np.array([[det.x1, det.y2], [det.x2, det.y2]], dtype=np.float64)
    belt_pts = calib.pixel_to_belt(pts_px)
    x0, x1 = float(belt_pts[0, 0]), float(belt_pts[1, 0])
    lo, hi = min(x0, x1), max(x0, x1)
    return lo, hi, max(0.01, hi - lo)


def split_touching_dets(
    dets: Sequence[Det],
    calib: BeltCalibration,
    L_med: float,
    split_ratio: float = 1.5,
) -> list[Det]:
    """Split merged detections whose belt-plane length exceeds split_ratio * L_med."""
    L_ref = max(float(L_med), 0.03)
    out: list[Det] = []
    for det in dets:
        x_lo, x_hi, len_x = det_belt_x_span(det, calib)
        if len_x <= split_ratio * L_ref:
            out.append(det)
            continue
        k = max(2, int(round(len_x / L_ref)))
        y_mid = (det.y1 + det.y2) * 0.5
        _ = y_mid
        w_px = det.x2 - det.x1
        for i in range(k):
            sx1 = det.x1 + (i / k) * w_px
            sx2 = det.x1 + ((i + 1) / k) * w_px
            out.append(
                Det(
                    x1=float(sx1),
                    y1=float(det.y1),
                    x2=float(sx2),
                    y2=float(det.y2),
                    conf=float(det.conf * 0.8),
                    cls=det.cls,
                    split=True,
                    split_idx=i,
                )
            )
    return out


@dataclass
class FluxRun:
    """Closed contiguous occupancy run across the count-line band."""

    t_start: float
    t_end: float
    S_start: float
    S_end: float
    run_len_m: float
    n_run: int
    max_raw_len_m: float


@dataclass
class FluxOutput:
    """Per-frame output of FluxCounter."""

    flux_count: int
    in_run: bool
    closed_run: FluxRun | None = None


class FluxCounter:
    """Independent ID-free counter integrating belt displacement while boxes overlap line band."""

    def __init__(self, calib: BeltCalibration, cfg: FluxConfig | None = None) -> None:
        self.calib = calib
        self.cfg = cfg or FluxConfig()
        self.flux_count: int = 0
        self.closed_runs: list[FluxRun] = []

        self._active: bool = False
        self._t_start: float = 0.0
        self._S_start: float = 0.0
        self._run_R: float = 0.0
        self._max_raw_len: float = 0.0
        self._last_t: float = 0.0
        self._last_S: float = 0.0
        self._last_dS: float = 0.0

    def _overlaps_line(self, dets: Sequence[Det]) -> tuple[bool, float]:
        x_c = self.calib.count_line_X
        half_band = self.cfg.line_band_m * 0.5
        lo_band, hi_band = x_c - half_band, x_c + half_band
        overlapped = False
        max_len = 0.0
        for det in dets:
            x_lo, x_hi, len_x = det_belt_x_span(det, self.calib)
            if x_hi >= lo_band and x_lo <= hi_band:
                overlapped = True
                max_len = max(max_len, len_x)
        return overlapped, max_len

    def step(
        self,
        t: float,
        S: float,
        dS: float,
        belt_state: BeltState,
        raw_dets: Sequence[Det],
        L_med: float,
        did_detect: bool = True,
    ) -> FluxOutput:
        """Advance flux counter for one frame."""
        if not did_detect:
            if self._active and belt_state != "STOPPED" and dS > 0.0:
                self._run_R += dS
                self._last_t, self._last_S = t, S
            return FluxOutput(flux_count=self.flux_count, in_run=self._active)

        overlapped, max_len = self._overlaps_line(raw_dets)
        closed: FluxRun | None = None

        if overlapped:
            step_ds = max(0.0, dS) if belt_state != "STOPPED" else 0.0
            if not self._active:
                self._active = True
                self._t_start = t
                self._S_start = S
                # Midpoint entry correction avoids full +dS overcount at low FPS
                self._run_R = 0.5 * step_ds
                self._max_raw_len = max_len
            else:
                self._run_R += step_ds
                self._max_raw_len = max(self._max_raw_len, max_len)
            self._last_t, self._last_S, self._last_dS = t, S, step_ds
        elif self._active:
            closed = self.flush(L_med)

        return FluxOutput(flux_count=self.flux_count, in_run=self._active, closed_run=closed)

    def flush(self, L_med: float) -> FluxRun | None:
        """Close any currently active run (e.g. when object leaves line or at end of video)."""
        if not self._active:
            return None
        eff_R = max(0.0, self._run_R + 0.5 * self._last_dS - self.cfg.line_band_m * 0.5)
        L_ref = max(float(L_med), 0.03)
        n_run = max(1, int(round(eff_R / L_ref)))
        self.flux_count += n_run
        run = FluxRun(
            t_start=self._t_start,
            t_end=self._last_t,
            S_start=self._S_start,
            S_end=self._last_S,
            run_len_m=round(eff_R, 4),
            n_run=n_run,
            max_raw_len_m=round(self._max_raw_len, 4),
        )
        self.closed_runs.append(run)
        self._active = False
        self._run_R = 0.0
        self._max_raw_len = 0.0
        return run
