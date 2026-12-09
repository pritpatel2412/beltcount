"""Unit tests for Phase 8 line efficiency analytics and --expected alerts."""

from __future__ import annotations

import pytest

from beltcount.analytics import BeltAnalytics


def test_analytics_throughput_utilisation_spacing_and_alerts() -> None:
    an = BeltAnalytics(expected=10)
    dt = 1.0
    S = 0.0
    count = 0

    # 30 s running at 0.4 m/s, 8 crossings spaced 1.5 m apart (every 3.75s -> 8 in 30s)
    for sec in range(40):
        t = float(sec)
        if 20 <= sec < 30:
            st = "STOPPED"
            new_c = 0
        else:
            st = "RUNNING"
            new_c = 1 if (sec % 4 == 2 and count < 8) else 0
            S += 0.4 * dt
        count += new_c
        snap = an.step(t, S, st, count, new_count_events=new_c)

    # 39 s elapsed: 10s stopped, 29s running -> ~74.4% utilisation
    # 7 intervals: 6 normal (1.6 m) + 1 spanning stopped period (0.8 m) -> mean 10.4 / 7 = 1.4857 m
    assert snap.utilisation_pct == pytest.approx(29.0 / 39.0 * 100.0, abs=0.5)
    assert snap.mean_spacing_m == pytest.approx(10.4 / 7.0, abs=1e-3)
    assert snap.order_alert == "NONE"

    summary = an.summarize(final_count=8, stops=[(20.0, 30.0)])
    assert summary["order_alert"] == "SHORTFALL"
    assert summary["delta"] == -2
    assert summary["stop_count"] == 1
    assert summary["downtime_total_s"] == pytest.approx(10.0)

    an_over = BeltAnalytics(expected=5)
    snap2 = an_over.step(1.0, 0.4, "RUNNING", 6, new_count_events=6)
    assert snap2.order_alert == "OVERAGE"
    assert an_over.summarize(6, [])["order_alert"] == "OVERAGE"
    assert BeltAnalytics(expected=5).summarize(5, [])["order_alert"] == "ON_TARGET"
