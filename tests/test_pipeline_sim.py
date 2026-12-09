"""Phase 5 end-to-end pipeline, capture, HUD, and CLI tests."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

from beltcount.config import load_config
from sim.belt_sim import generate_scenario, load_scenarios
from tools.calibrate import calibrate_from_sim_gt


def test_end_to_end_pipeline_and_outputs(tmp_path: Path) -> None:
    sc = dict(load_scenarios()["stop_start"])
    sc["stop_count"] = 2
    vp, gp = generate_scenario("stop_start", sc, tmp_path / "sim", fps=25.0, duration_override=14.0)
    gt = json.loads(gp.read_text(encoding="utf-8"))

    cam_yaml = tmp_path / "cam.yaml"
    calibrate_from_sim_gt(gp, None, cam_yaml)

    out_root = tmp_path / "out"
    proc = subprocess.run(
        [
            sys.executable, "-m", "beltcount.run",
            "--video", str(vp),
            "--config", str(cam_yaml),
            "--expected", str(gt["true_count"]),
            "--headless",
            "--save", str(out_root),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    runs = list(out_root.glob("run_*"))
    assert len(runs) == 1
    run_dir = runs[0]
    for fname in ("annotated.mp4", "events.jsonl", "per_frame.csv", "summary.json"):
        assert (run_dir / fname).exists(), f"Missing {fname}"
    assert (run_dir / "annotated.mp4").stat().st_size > 1000

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["final_count"] == gt["true_count"]
    assert summary["shortfall"] == 0
    assert summary["end_to_end_fps"] > 0
    assert summary["analytics"]["order_alert"] == "ON_TARGET"
    assert 0.0 < summary["analytics"]["utilisation_pct"] <= 100.0
    assert summary["analytics"]["throughput_avg_opm"] > 0.0

    with (run_dir / "per_frame.csv").open(encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == len(gt["frames"])

    ev_lines = (run_dir / "events.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert any(json.loads(ln)["type"] == "COUNT" for ln in ev_lines)


def test_hud_source_kind_and_stopped_border() -> None:
    import numpy as np
    from beltcount.calib import BeltCalibration
    from beltcount.hud import HudRenderer
    from beltcount.pipeline import _infer_source_kind
    from beltcount.run import build_parser

    assert _infer_source_kind("samples/sim/regular_25fps.mp4", None) == "SIM"
    assert _infer_source_kind("samples/real/clip1_tune.mp4", None) == "REAL"
    assert _infer_source_kind("samples/sim/foo.mp4", "real") == "REAL"
    args = build_parser().parse_args(["--video", "v.mp4", "--source-kind", "real"])
    assert args.source_kind == "real"

    cal = BeltCalibration(
        H=np.eye(3),
        roi_poly_px=np.array([[40, 200], [1200, 200], [1200, 560], [40, 560]], dtype=float),
        count_line_px=np.array([[640, 200], [640, 560]], dtype=float),
        count_line_X=0.80,
    )
    hud = HudRenderer(cal, expected=72, source_kind="REAL")
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    out = hud.render(frame, 5.0, 13, "high", 0.0, "STOPPED", 0.36, [], 25.0, {"motion": 5.0, "detect": 4.0, "total": 10.0}, ["SPLIT", "LOW_TEXTURE"], stopped_s=2.1)
    # Red border check on STOPPED state (BGR pixel at border)
    assert out[3, 640, 2] > 180 and out[3, 640, 0] < 90
