"""Line efficiency analytics (OEE-lite): throughput, utilisation, spacing, and order alerts."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from beltcount.belt_state import BeltState

OrderAlert = Literal["NONE", "ON_TARGET", "SHORTFALL", "OVERAGE"]


@dataclass
class AnalyticsSnapshot:
    """Live analytics telemetry computed per frame."""

    throughput_30s_opm: float
    throughput_5m_opm: float
    utilisation_pct: float
    mean_spacing_m: float | None
    order_alert: OrderAlert


class BeltAnalytics:
    """Tracks throughput windows (30s/5m), belt utilisation, stops, spacing, and expected alerts."""

    def __init__(self, expected: int | None = None) -> None:
        self.expected = expected
        self._prev_t: float | None = None
        self._total_s: float = 0.0
        self._running_s: float = 0.0
        self._slow_s: float = 0.0
        self._stopped_s: float = 0.0
        self._reversed_s: float = 0.0

        self._cross_times_30s: deque[float] = deque()
        self._cross_times_5m: deque[float] = deque()
        self._cross_S_list: list[float] = []
        self._cross_t_list: list[float] = []
        self._last_alert: OrderAlert = "NONE"

    def step(
        self,
        t: float,
        S: float,
        belt_state: BeltState,
        count: int,
        new_count_events: int = 0,
    ) -> AnalyticsSnapshot:
        """Update live OEE-lite metrics for one frame."""
        dt = max(0.0, t - self._prev_t) if self._prev_t is not None else 0.0
        self._prev_t = t
        if dt > 0.0:
            self._total_s += dt
            if belt_state == "RUNNING":
                self._running_s += dt
            elif belt_state == "SLOW":
                self._running_s += dt
                self._slow_s += dt
            elif belt_state == "STOPPED":
                self._stopped_s += dt
            elif belt_state == "REVERSED":
                self._reversed_s += dt

        for _ in range(max(0, int(new_count_events))):
            self._cross_times_30s.append(t)
            self._cross_times_5m.append(t)
            self._cross_S_list.append(S)
            self._cross_t_list.append(t)

        while self._cross_times_30s and self._cross_times_30s[0] < t - 30.0:
            self._cross_times_30s.popleft()
        while self._cross_times_5m and self._cross_times_5m[0] < t - 300.0:
            self._cross_times_5m.popleft()

        win_30 = min(max(self._total_s, 1.0), 30.0)
        win_5m = min(max(self._total_s, 1.0), 300.0)
        rate_30s = (len(self._cross_times_30s) / win_30) * 60.0
        rate_5m = (len(self._cross_times_5m) / win_5m) * 60.0
        util_pct = (self._running_s / self._total_s * 100.0) if self._total_s > 1e-6 else 0.0

        spacing_m: float | None = None
        if len(self._cross_S_list) >= 2:
            diffs = np.diff(np.asarray(self._cross_S_list, dtype=np.float64))
            pos_diffs = diffs[diffs > 0.01]
            if len(pos_diffs) > 0:
                spacing_m = float(np.mean(pos_diffs))

        alert: OrderAlert = "NONE"
        if self.expected is not None:
            if count > self.expected:
                alert = "OVERAGE"
            elif count == self.expected:
                alert = "ON_TARGET"
        self._last_alert = alert

        return AnalyticsSnapshot(
            throughput_30s_opm=round(rate_30s, 2),
            throughput_5m_opm=round(rate_5m, 2),
            utilisation_pct=round(util_pct, 2),
            mean_spacing_m=round(spacing_m, 4) if spacing_m is not None else None,
            order_alert=alert,
        )

    def summarize(self, final_count: int, stops: list[tuple[float, float]]) -> dict[str, Any]:
        """Produce end-of-run analytics dictionary including shortfall/overage alert."""
        total_min = max(self._total_s / 60.0, 1e-6)
        avg_opm = final_count / total_min
        stop_durs = [max(0.0, b - a) for a, b in stops]

        spacing_m: float | None = None
        headway_s: float | None = None
        if len(self._cross_S_list) >= 2:
            ds = np.diff(np.asarray(self._cross_S_list, dtype=np.float64))
            dt_arr = np.diff(np.asarray(self._cross_t_list, dtype=np.float64))
            pos_s = ds[ds > 0.01]
            pos_t = dt_arr[dt_arr > 0.01]
            if len(pos_s) > 0:
                spacing_m = round(float(np.mean(pos_s)), 4)
            if len(pos_t) > 0:
                headway_s = round(float(np.mean(pos_t)), 3)

        final_alert: OrderAlert = "NONE"
        delta: int | None = None
        if self.expected is not None:
            delta = final_count - self.expected
            if delta < 0:
                final_alert = "SHORTFALL"
            elif delta > 0:
                final_alert = "OVERAGE"
            else:
                final_alert = "ON_TARGET"

        return {
            "total_duration_s": round(self._total_s, 3),
            "running_s": round(self._running_s, 3),
            "slow_s": round(self._slow_s, 3),
            "stopped_s": round(self._stopped_s, 3),
            "reversed_s": round(self._reversed_s, 3),
            "utilisation_pct": round((self._running_s / max(self._total_s, 1e-6)) * 100.0, 2),
            "throughput_avg_opm": round(avg_opm, 2),
            "stop_count": len(stop_durs),
            "downtime_total_s": round(sum(stop_durs), 3),
            "stop_max_s": round(max(stop_durs), 3) if stop_durs else 0.0,
            "mean_spacing_m": spacing_m,
            "mean_headway_s": headway_s,
            "expected": self.expected,
            "delta": delta,
            "order_alert": final_alert,
        }
