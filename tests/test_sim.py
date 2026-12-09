"""Tests for synthetic belt simulator (Phase 1)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from sim.belt_sim import (
    COUNT_LINE_X,
    _compute_crossings,
    _simulate_belt_timeline,
    _spawn_objects,
    generate_scenario,
    load_scenarios,
)


def test_regular_and_uneven_sim_generation(tmp_path: Path) -> None:
    scenarios = load_scenarios()
    assert "regular" in scenarios
    assert "uneven" in scenarios

    v_reg, g_reg = generate_scenario("regular", scenarios["regular"], tmp_path, fps=10.0, duration_override=12.0)
    assert v_reg.exists() and v_reg.stat().st_size > 1000
    gt = json.loads(g_reg.read_text(encoding="utf-8"))
    assert gt["true_count"] >= 4
    assert len(gt["frames"]) == 120

    H = np.array(gt["calib"]["H"], dtype=np.float64)
    a4 = np.array([gt["calib"]["a4_corners_px"]], dtype=np.float64)
    rect = cv2.perspectiveTransform(a4, H)[0]
    w_m = float(np.linalg.norm(rect[1] - rect[0]))
    h_m = float(np.linalg.norm(rect[3] - rect[0]))
    assert abs(w_m - 0.297) < 1e-4
    assert abs(h_m - 0.210) < 1e-4

    cap = cv2.VideoCapture(str(v_reg))
    assert cap.isOpened()
    ok, frame = cap.read()
    cap.release()
    assert ok and frame.shape == (720, 1280, 3)


def test_all_eight_scenarios_timeline_and_object_counts() -> None:
    scenarios = load_scenarios()
    expected = {
        "regular",
        "uneven",
        "touching",
        "ramp",
        "stop_start",
        "reverse",
        "light",
        "detector_dropout",
        "phantom",
    }
    assert set(scenarios.keys()) == expected

    for name, sc in scenarios.items():
        cfg = dict(sc)
        rng = np.random.default_rng(int(cfg["seed"]))
        if cfg["speed_profile"] == "stop_start":
            from sim.belt_sim import _build_stops

            cfg["_stops"] = _build_stops(cfg["duration_s"], rng, count=int(cfg["stop_count"]))
            assert len(cfg["_stops"]) == 10
        ts, vs, ss = _simulate_belt_timeline(cfg["duration_s"], cfg["speed_profile"], cfg["v_nom"], cfg)
        objs = _spawn_objects(float(np.max(ss)), cfg, rng)
        _, net_count = _compute_crossings(objs, ts, vs, ss)
        assert net_count >= 60, f"{name} produced only {net_count} crossings (< 60)"

        if name == "ramp":
            assert vs.min() <= 0.31 * cfg["v_nom"]
        elif name == "reverse":
            assert vs.min() < 0.0
        elif name == "stop_start":
            assert np.any(vs == 0.0)


def test_stress_scenarios_render_short(tmp_path: Path) -> None:
    scenarios = load_scenarios()
    for name in ("stop_start", "ramp", "reverse", "light", "touching", "detector_dropout"):
        v_path, g_path = generate_scenario(name, scenarios[name], tmp_path, fps=10.0, duration_override=8.0)
        assert v_path.exists() and g_path.exists()
        gt = json.loads(g_path.read_text(encoding="utf-8"))
        assert gt["scenario"] == name
        assert len(gt["frames"]) == 80
        if name == "detector_dropout":
            dropped = sum(1 for fr in gt["frames"] for o in fr["objects"] if o["dropped"])
            assert dropped > 0
        if name == "light":
            lumas = [abs(fr["luma_offset"]) for fr in gt["frames"]]
            assert max(lumas) > 25.0
        assert gt["calib"]["count_line_X"] == COUNT_LINE_X
