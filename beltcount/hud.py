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


CHIP_COLORS: dict[str, tuple[tuple[int, int, int], tuple[int, int, int]]] = {
    "SPLIT": ((235, 190, 50), (255, 225, 120)),
    "LIGHT": ((0, 210, 255), (140, 235, 255)),
    "LOW TEXTURE": ((40, 145, 255), (130, 195, 255)),
    "RECONCILED": ((215, 95, 235), (245, 175, 255)),
    "OVERAGE": ((60, 60, 240), (130, 130, 255)),
}


class HudRenderer:
    """Draws spec §9 telemetry, per-object overlays, and 30 s sparklines onto frames."""

    def __init__(self, calib: BeltCalibration, expected: int | None = None, source_kind: str = "SIM") -> None:
        self.calib = calib
        self.expected = expected
        self.source_kind = source_kind.upper() if source_kind else "SIM"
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

    def _draw_pill(
        self,
        canvas: np.ndarray,
        text: str,
        x1: int,
        y1: int,
        scale: float,
        border_col: tuple[int, int, int],
        text_col: tuple[int, int, int],
        fill_bgr: tuple[int, int, int] | None = None,
        thickness: int = 2,
    ) -> int:
        h, w = canvas.shape[:2]
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        px, py = 10, 6
        x2 = min(w - 6, x1 + tw + 2 * px)
        y2 = min(h - 6, y1 + th + base + 2 * py)
        x1c = max(6, x1)
        y1c = max(6, y1)
        if x2 > x1c and y2 > y1c:
            if fill_bgr is not None:
                roi = canvas[y1c:y2, x1c:x2]
                bg = np.full_like(roi, fill_bgr)
                cv2.addWeighted(bg, 0.82, roi, 0.18, 0.0, dst=roi)
            else:
                self._darken_roi(canvas, x1c, y1c, x2, y2, alpha=0.76)
            cv2.rectangle(canvas, (x1c, y1c), (x2, y2), border_col, 2)
            cv2.putText(canvas, text, (x1c + px, y2 - py - base // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, text_col, thickness, cv2.LINE_AA)
        return x2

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
        stopped_s: float = 0.0,
        is_end: bool = False,
    ) -> np.ndarray:
        """Render HUD overlay onto a copy of frame and return annotated BGR image."""
        canvas = frame.copy()
        h, w = canvas.shape[:2]
        s_ui = max(0.75, h / 720.0)
        self._hist_v.append((t, v_belt))
        self._hist_c.append((t, count))
        cutoff = t - 30.0
        while self._hist_v and self._hist_v[0][0] < cutoff:
            self._hist_v.popleft()
        while self._hist_c and self._hist_c[0][0] < cutoff:
            self._hist_c.popleft()

        if len(self.calib.roi_poly_px) >= 3:
            cv2.polylines(canvas, [np.rint(self.calib.roi_poly_px).astype(np.int32)], True, (190, 170, 50), 1, cv2.LINE_AA)
        x_line: float | None = None
        if len(self.calib.count_line_px) == 2:
            p0, p1 = np.rint(self.calib.count_line_px).astype(np.int32)
            cv2.line(canvas, tuple(p0), tuple(p1), (0, 235, 255), 2, cv2.LINE_AA)
            x_line = float(0.5 * (self.calib.count_line_px[0, 0] + self.calib.count_line_px[1, 0]))

        # Per-object boxes + labels >= 18px at 720p, dark semi-transparent bg, offset away from count line
        lbl_scale = 0.68 * s_ui
        placed_boxes: list[tuple[int, int, int, int]] = []
        for tr in sorted(tracks, key=lambda item: item.bbox[1]):
            x1, y1, x2, y2 = [int(round(v)) for v in tr.bbox]
            col = self._slip_color(tr, v_nom)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), col, 2 if tr.confirmed else 1)
            v_cms = (tr.v_obj if tr.v_obj is not None else v_belt) * 100.0
            tag = f"#{tr.id} {v_cms:.0f}cm/s" + (" [S]" if tr.split else "")
            (lw, lh), base = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, lbl_scale, 2)
            pad = 5
            lx = x1
            if x_line is not None:
                cx = 0.5 * (x1 + x2)
                if cx <= x_line:
                    if lx + lw + pad > x_line - 8:
                        lx = int(round(x_line)) - lw - pad - 10
                else:
                    if lx - pad < x_line + 8:
                        lx = int(round(x_line)) + pad + 10
            lx = max(pad + 8, min(w - lw - pad - 8, lx))
            ly_bot = y1 - 8
            ly_top = ly_bot - lh - 2 * pad - base // 2
            if ly_top < 8:
                ly_top = y2 + 8
                ly_bot = ly_top + lh + 2 * pad + base // 2
            # Nudge vertically if colliding with another track's label
            for px1, py1, px2, py2 in placed_boxes:
                if not (lx + lw + pad < px1 or lx - pad > px2 or ly_bot < py1 or ly_top > py2):
                    shift = (ly_bot - py1) + 4
                    if ly_top - shift >= 8:
                        ly_top -= shift
                        ly_bot -= shift
            bx1, by1 = max(4, lx - pad), max(4, ly_top)
            bx2, by2 = min(w - 4, lx + lw + pad), min(h - 4, ly_bot)
            self._darken_roi(canvas, bx1, by1, bx2, by2, alpha=0.78)
            cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (55, 62, 70), 1)
            cv2.putText(canvas, tag, (lx, by2 - pad - base // 2), cv2.FONT_HERSHEY_SIMPLEX, lbl_scale, col, 2, cv2.LINE_AA)
            placed_boxes.append((bx1, by1, bx2, by2))

        if belt_state == "STOPPED":
            cv2.rectangle(canvas, (3, 3), (w - 4, h - 4), (45, 45, 240), 6)

        # Top-left HUD box
        has_an = analytics is not None
        box_h = int((102 + (24 if has_an else 0)) * s_ui)
        box_w = min(int(480 * s_ui), w - 210)
        self._darken_roi(canvas, 12, 12, max(220, 12 + box_w), min(12 + box_h, h - 4), alpha=0.78)

        conf_col = (70, 220, 90) if count_conf == "high" else ((0, 195, 255) if count_conf == "med" else (60, 60, 240))
        cnt_text = f"COUNT {count}"
        cnt_scale = 0.85 * s_ui
        (cw, _), _ = cv2.getTextSize(cnt_text, cv2.FONT_HERSHEY_SIMPLEX, cnt_scale, 2)
        y1_row = 12 + int(30 * s_ui)
        cv2.putText(canvas, cnt_text, (22, y1_row), cv2.FONT_HERSHEY_SIMPLEX, cnt_scale, conf_col, 2, cv2.LINE_AA)
        x_cur = 22 + cw + 14
        if self.expected is not None:
            exp_text = f"expected {self.expected}"
            exp_scale = 0.54 * s_ui
            (ew, _), _ = cv2.getTextSize(exp_text, cv2.FONT_HERSHEY_SIMPLEX, exp_scale, 1)
            cv2.putText(canvas, exp_text, (x_cur, y1_row - 2), cv2.FONT_HERSHEY_SIMPLEX, exp_scale, (175, 182, 192), 1, cv2.LINE_AA)
            x_cur += ew + 12
            if count > self.expected:
                cv2.putText(canvas, f"OVERAGE +{count - self.expected}", (x_cur, y1_row - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.54 * s_ui, (60, 150, 255), 2, cv2.LINE_AA)
            elif is_end:
                if count < self.expected:
                    cv2.putText(canvas, f"SHORTFALL -{self.expected - count}", (x_cur, y1_row - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.54 * s_ui, (60, 80, 250), 2, cv2.LINE_AA)
                else:
                    cv2.putText(canvas, "ON TARGET", (x_cur, y1_row - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.54 * s_ui, (70, 220, 90), 2, cv2.LINE_AA)
        else:
            cv2.putText(canvas, f"[{count_conf.upper()}]", (x_cur, y1_row - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.54 * s_ui, conf_col, 2, cv2.LINE_AA)

        st_col = STATE_COLORS.get(belt_state, (220, 220, 220))
        y2_row = y1_row + int(28 * s_ui)
        cv2.putText(canvas, f"BELT: {v_belt:+.2f} m/s [{belt_state}]", (22, y2_row), cv2.FONT_HERSHEY_SIMPLEX, 0.62 * s_ui, st_col, 2, cv2.LINE_AA)

        y3_row = y2_row + int(24 * s_ui)
        ms_str = f"FPS:{fps_est:4.1f} | mot:{stage_ms.get('motion', 0):.1f} det:{stage_ms.get('detect', 0):.1f} tot:{stage_ms.get('total', 0):.1f}ms"
        cv2.putText(canvas, ms_str, (22, y3_row), cv2.FONT_HERSHEY_SIMPLEX, 0.48 * s_ui, (215, 220, 230), 1, cv2.LINE_AA)
        if analytics is not None:
            y4_row = y3_row + int(22 * s_ui)
            an_str = f"RATE: {analytics.throughput_30s_opm:.1f}/min | UTIL: {analytics.utilisation_pct:.0f}%"
            cv2.putText(canvas, an_str, (22, y4_row), cv2.FONT_HERSHEY_SIMPLEX, 0.48 * s_ui, (180, 230, 200), 1, cv2.LINE_AA)

        # Transient flag chips below top-left panel
        chip_map = {"LIGHT_CHANGE": "LIGHT", "LOW_TEXTURE": "LOW TEXTURE"}
        chips: list[str] = []
        for raw_fl in flags:
            lbl = chip_map.get(raw_fl, raw_fl)
            if lbl not in chips:
                chips.append(lbl)
        cx_chip = 12
        cy_chip = 12 + box_h + 8
        for chip in chips:
            b_col, t_col = CHIP_COLORS.get(chip, ((0, 180, 255), (140, 220, 255)))
            cx_chip = self._draw_pill(canvas, chip, cx_chip, cy_chip, 0.52 * s_ui, b_col, t_col, thickness=2) + 8

        # Top-right SIM/REAL badge + STOPPED timer
        src_scale = 0.72 * s_ui
        (sw, sh), sbase = cv2.getTextSize(self.source_kind, cv2.FONT_HERSHEY_SIMPLEX, src_scale, 2)
        src_x = w - sw - 34
        if self.source_kind == "SIM":
            src_border, src_text, src_fill = (30, 145, 240), (140, 220, 255), (25, 45, 70)
        else:
            src_border, src_text, src_fill = (75, 215, 100), (145, 250, 165), (22, 55, 28)
        self._draw_pill(canvas, self.source_kind, src_x, 12, src_scale, src_border, src_text, fill_bgr=src_fill, thickness=2)

        if belt_state == "STOPPED":
            stp_text = f"STOPPED {stopped_s:.1f} s"
            stp_scale = 0.70 * s_ui
            (stw, _), _ = cv2.getTextSize(stp_text, cv2.FONT_HERSHEY_SIMPLEX, stp_scale, 2)
            stp_x = w - stw - 34
            stp_y = 12 + sh + sbase + 20
            self._draw_pill(canvas, stp_text, stp_x, stp_y, stp_scale, (65, 65, 255), (255, 255, 255), fill_bgr=(30, 30, 175), thickness=2)

        self._draw_sparklines(canvas, t)
        return canvas
