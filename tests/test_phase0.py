"""Phase 0 tests: config loading/saving, JSONL event writer, and CLI help."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from beltcount.config import AppConfig, load_config, save_config
from beltcount.events import BeltEvent, EventWriter


def test_load_default_and_override_config(tmp_path: Path) -> None:
    cfg = load_config("configs/demo_cam.yaml")
    assert isinstance(cfg, AppConfig)
    assert cfg.detector.backend == "yolo26_onnx"
    assert cfg.calib.fps_hint == 10.0
    assert cfg.calib.a4_length_m == pytest.approx(0.297)

    custom = tmp_path / "custom.yaml"
    cfg.ledger.ghost_s = 1.1
    save_config(cfg, custom)
    reloaded = load_config(custom)
    assert reloaded.ledger.ghost_s == pytest.approx(1.1)


def test_reject_unknown_config_key(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("calib:\n  nonexistent_key: 42\n", encoding="utf-8")
    with pytest.raises(ValueError, match="nonexistent_key"):
        load_config(bad)


def test_event_writer_schema(tmp_path: Path) -> None:
    out_path = tmp_path / "events.jsonl"
    with EventWriter(out_path) as writer:
        writer.emit(
            BeltEvent(
                t=1.23456,
                type="COUNT",
                id=7,
                count=3,
                v_obj=0.412,
                v_belt=0.405,
                conf="high",
                frame=31,
            )
        )
        writer.emit(
            BeltEvent(
                t=2.5,
                type="STATE",
                count=3,
                v_belt=0.0,
                conf="high",
                frame=62,
                extra={"state": "STOPPED"},
            )
        )

    lines = out_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first == {
        "t": 1.2346,
        "type": "COUNT",
        "count": 3,
        "v_belt": 0.405,
        "conf": "high",
        "frame": 31,
        "id": 7,
        "v_obj": 0.412,
    }
    second = json.loads(lines[1])
    assert second["state"] == "STOPPED"
    assert "id" not in second


def test_cli_help_runs() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "beltcount.run", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--video" in proc.stdout
    assert "--expected" in proc.stdout
