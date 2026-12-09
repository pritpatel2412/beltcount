"""Live HUD overlay renderer: counts, speeds, slip colors, flags, and 30s sparklines."""

from __future__ import annotations

from collections import deque
from typing import Sequence

import cv2
import numpy as np

from beltcount.analytics import AnalyticsSnapshot
from beltcount.belt_state import BeltState
from beltcount.calib import BeltCalibration
from beltcount.ledger import LedgerEntry

STATE_COLORS: dict[str, tuple[int, int, int]] = {
    "RUNNING": (70, 220, 90),
    "SLOW": (0, 200, 255),
    "STOPPED": (70, 70, 240),
    "REVERSED": (235, 200, 40),
    "UNKNOWN": (160, 160, 160),
}


class HudRenderer:
    """Draws spec §9 telemetry, per-object overlays, and 30 s sparklines onto frames."""

    def __init__(self, calib: BeltCalibration, expected: int | None = None) -> None:
        self.calib = calib
        self.expected = expected
        self._hist_v: deque[tuple[float, float]] = deque()
        self._hist_c: deque[tuple[float, int]] = deque()

    def _slip_color(self, entry: LedgerEntry, v_nom: float) -> tuple[int, int, int]:
        if not entry.confirmed:
            return (160, 160, 160)
        if entry.slip is None or v_nom <= 1e-3:
            return (70, 220, 90)
        ratio = abs(entry.slip) / v_nom
        if entry.slip_active or ratio > 0.15:
            return (60, 60, 240)
        if ratio > 0.08:
            return (0, 195, 255)
        return (70, 220, 90)

    def _darken_roi(self, canvas: np.ndarray, x1: int, y1: int, x2: int, y2: int, alpha: float = 0.74) -> None:
        """Darken only the small rectangular HUD slice instead of copying the whole frame."""
        roi = canvas[y1:y2, x1:x2]
        roi[:] = cv2.convertScaleAbs(roi, alpha=1.0 - alpha, beta=18.0 * alpha)

    def _draw_sparklines(self, canvas: np.ndarray, t: float) -> None:
        h, w = canvas.shape[:2]
        panel_h = 68
        y0 = h - panel_h - 10
        if y0 < 200 or w < 420:
            return
        self._darken_roi(canvas, 12, y0, w - 12, h - 10, alpha=0.72)

        half_w = (w - 60) // 2
        self._plot_series(
            canvas, [(pt[0], pt[1]) for pt in self._hist_v], t, 22, y0 + 18, half_w, panel_h - 26,
            (90, 220, 255), "BELT v (30s)", zero_ref=True,
        )
        self._plot_series(
            canvas, [(pt[0], float(pt[1])) for pt in self._hist_c], t, 40 + half_w, y0 + 18, half_w, panel_h - 26,
            (90, 235, 130), "COUNT (30s)", zero_ref=False,
        )

    def _plot_series(
        self,
        canvas: np.ndarray,
        pts: list[tuple[float, float]],
        t_now: float,
        x0: int,
        y0: int,
        pw: int,
        ph: int,
        color: tuple[int, int, int],
        label: str,
        zero_ref: bool,
    ) -> None:
        cv2.putText(canvas, label, (x0, y0 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 205, 215), 1)
        cv2.rectangle(canvas, (x0, y0), (x0 + pw, y0 + ph), (55, 60, 68), 1)
        if len(pts) < 2:
            return
        vals = [v for _, v in pts]
        vmin = min(0.0, min(vals)) if zero_ref else min(vals)
        vmax = max(vals)
        if vmax - vmin < 1e-4:
            vmax = vmin + 1.0
        t_start = max(0.0, t_now - 30.0)
        poly = []
        for ts, val in pts:
            fx = np.clip((ts - t_start) / 30.0, 0.0, 1.0)
            fy = (val - vmin) / (vmax - vmin)
            px = int(round(x0 + fx * (pw - 2)))
            py = int(round(y0 + ph - 2 - fy * (ph - 4)))
            poly.append((px, py))
        cv2.polylines(canvas, [np.array(poly, dtype=np.int32)], False, color, 2, cv2.LINE_AA)

    def render(
        self,
        frame: np.ndarray,
        t: float,
        count: int,
        count_conf: str,
        v_belt: float,
        belt_state: BeltState,
        v_nom: float,
        tracks: Sequence[LedgerEntry],
        fps_est: float,
        stage_ms: dict[str, float],
        flags: Sequence[str],
        analytics: AnalyticsSnapshot | None = None,
    ) -> np.ndarray:
        """Render HUD overlay onto a copy of frame and return annotated BGR image."""
        canvas = frame.copy()
        self._hist_v.append((t, v_belt))
        self._hist_c.append((t, count))
        cutoff = t - 30.0
        while self._hist_v and self._hist_v[0][0] < cutoff:
            self._hist_v.popleft()
        while self._hist_c and self._hist_c[0][0] < cutoff:
            self._hist_c.popleft()

        if len(self.calib.roi_poly_px) >= 3:
            cv2.polylines(canvas, [np.rint(self.calib.roi_poly_px).astype(np.int32)], True, (190, 170, 50), 1, cv2.LINE_AA)
        if len(self.calib.count_line_px) == 2:
            p0, p1 = np.rint(self.calib.count_line_px).astype(np.int32)
            cv2.line(canvas, tuple(p0), tuple(p1), (0, 235, 255), 2, cv2.LINE_AA)

        for tr in tracks:
            x1, y1, x2, y2 = [int(round(v)) for v in tr.bbox]
            col = self._slip_color(tr, v_nom)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), col, 2 if tr.confirmed else 1)
            v_cms = (tr.v_obj if tr.v_obj is not None else v_belt) * 100.0
            tag = f"#{tr.id} {v_cms:.0f}cm/s" + (" [S]" if tr.split else "")
            cv2.putText(canvas, tag, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2, cv2.LINE_AA)

        # Top-left HUD box
        extra_rows = (1 if analytics is not None else 0) + (1 if flags else 0)
        box_h = 98 + 24 * extra_rows
        self._darken_roi(canvas, 12, 12, min(440, canvas.shape[1] - 4), min(12 + box_h, canvas.shape[0] - 4), alpha=0.76)

        conf_col = (70, 220, 90) if count_conf == "high" else ((0, 195, 255) if count_conf == "med" else (60, 60, 240))
        exp_str = f" / {self.expected} ({count - self.expected:+d})" if self.expected is not None else ""
        cv2.putText(canvas, f"COUNT: {count}{exp_str} [{count_conf.upper()}]", (22, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.72, conf_col, 2)

        st_col = STATE_COLORS.get(belt_state, (220, 220, 220))
        cv2.putText(canvas, f"BELT: {v_belt:+.2f} m/s [{belt_state}]", (22, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.60, st_col, 2)

        ms_str = f"FPS:{fps_est:4.1f} | mot:{stage_ms.get('motion', 0):.1f} det:{stage_ms.get('detect', 0):.1f} tot:{stage_ms.get('total', 0):.1f}ms"
        cv2.putText(canvas, ms_str, (22, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (215, 220, 230), 1)
        y_cur = 116
        if analytics is not None:
            an_str = f"RATE: {analytics.throughput_30s_opm:.1f}/min | UTIL: {analytics.utilisation_pct:.0f}%"
            if analytics.order_alert != "NONE":
                an_str += f" | {analytics.order_alert}"
            cv2.putText(canvas, an_str, (22, y_cur), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 230, 200), 1)
            y_cur += 24
        if flags:
            cv2.putText(canvas, "FLAGS: " + " ".join(sorted(set(flags))), (22, y_cur), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 180, 255), 2)

        self._draw_sparklines(canvas, t)
        return canvas
