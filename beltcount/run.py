"""CLI entrypoint for beltcount: python -m beltcount.run ..."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from beltcount.config import load_config, setup_logging


def build_parser() -> argparse.ArgumentParser:
    """Build command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m beltcount.run",
        description="Real-time conveyor belt counter (count, belt speed, per-object speed).",
    )
    parser.add_argument("--video", required=True, help="Video file path or RTSP URL")
    parser.add_argument("--config", default="configs/demo_cam.yaml", help="Camera YAML config path")
    parser.add_argument("--det-stride", type=int, default=None, help="Run detector every N frames")
    parser.add_argument("--fps-cap", type=float, default=None, help="Optional processing FPS cap")
    parser.add_argument("--expected", type=int, default=None, help="Expected dispatch order count N")
    parser.add_argument("--source-kind", choices=["sim", "real"], default=None, help="HUD badge (auto-inferred if omitted)")
    parser.add_argument("--headless", action="store_true", help="Disable live OpenCV display window")
    parser.add_argument("--save", default=None, help="Output directory override (default from config)")
    parser.add_argument("--log-level", default="INFO", help="Logging verbosity")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint; delegates execution to beltcount.pipeline once available."""
    parser = build_parser()
    args = parser.parse_args(argv)
    logger = setup_logging(args.log_level)

    cfg = load_config(args.config)
    if args.det_stride is not None:
        cfg.detector.det_stride = max(1, args.det_stride)
    if args.headless:
        cfg.output.headless = True
    if args.save is not None:
        cfg.output.out_dir = str(Path(args.save))

    try:
        from beltcount.pipeline import run_pipeline
    except ImportError as exc:
        logger.error("Pipeline module not implemented yet: %s", exc)
        return 2

    summary = run_pipeline(
        video=args.video,
        cfg=cfg,
        fps_cap=args.fps_cap,
        expected=args.expected,
        source_kind=args.source_kind,
    )
    print(
        f"Done: count={summary['final_count']} ({summary['count_conf']}) | "
        f"fps={summary['end_to_end_fps']} | out={summary['run_dir']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
