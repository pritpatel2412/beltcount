"""Interactive A4 homography calibration tool and simulator auto-calibrator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from beltcount.calib import BeltCalibration, compute_a4_homography
from beltcount.config import load_config, save_config


def _collect_points(image: np.ndarray, prompt: str, max_points: int | None = None) -> list[list[float]]:
    """Open an OpenCV window to collect clicked 2D points."""
    pts: list[list[float]] = []
    win = "beltcount calibration"

    def _on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            if max_points is None or len(pts) < max_points:
                pts.append([float(x), float(y)])

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, _on_mouse)
    while True:
        canvas = image.copy()
        cv2.putText(canvas, prompt, (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
        for idx, (px, py) in enumerate(pts):
            cv2.circle(canvas, (int(px), int(py)), 5, (0, 255, 0), -1)
            cv2.putText(canvas, str(idx + 1), (int(px) + 6, int(py) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        if len(pts) >= 2:
            arr = np.rint(pts).astype(np.int32)
            cv2.polylines(canvas, [arr], isClosed=(max_points == 4 and len(pts) == 4), color=(255, 180, 0), thickness=2)
        cv2.imshow(win, canvas)
        key = cv2.waitKey(30) & 0xFF
        if max_points is not None and len(pts) >= max_points:
            break
        if key in (13, 10, 32) and len(pts) >= 3:
            break
        if key == 27:
            raise RuntimeError("Calibration cancelled by user.")
    cv2.destroyWindow(win)
    return pts


def calibrate_from_sim_gt(
    gt_path: str | Path,
    base_config: str | Path | None,
    out_yaml: str | Path,
) -> Path:
    """Create camera YAML directly from simulator ground-truth A4/ROI/line metadata."""
    gt = json.loads(Path(gt_path).read_text(encoding="utf-8"))
    cal = gt["calib"]
    H = compute_a4_homography(cal["a4_corners_px"], target_size=(0.297, 0.210))
    bc = BeltCalibration(
        H=H,
        roi_poly_px=np.asarray(cal["roi_poly_px"], dtype=np.float64),
        count_line_px=np.asarray(cal["count_line_px"], dtype=np.float64),
        count_line_X=0.0,
        belt_axis_rad=float(cal.get("belt_axis_rad", 0.0)),
        fps_hint=float(gt.get("fps", 25.0)),
        v_nominal_mps=cal.get("v_nominal_mps"),
        L_nominal_m=cal.get("L_nominal_m"),
        W_obj_m=float(cal.get("W_obj_m", 0.10)),
    )
    cfg = load_config(base_config) if base_config else load_config()
    bc.write_to_config(cfg.calib)
    out = Path(out_yaml)
    save_config(cfg, out)
    return out


def calibrate_interactive(
    source: str,
    base_config: str | Path | None,
    out_yaml: str | Path,
    target_size: tuple[float, float],
    frame_idx: int = 0,
) -> Path:
    """Run interactive 4-click A4 + ROI + count-line calibration on frame 0."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video/image: {source}")
    if frame_idx > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    cap.release()
    if not ok:
        raise RuntimeError(f"Failed to read frame {frame_idx} from {source}")

    a4_px = _collect_points(frame, "Click 4 A4 corners: TL, TR, BR, BL (long edge = belt travel)", max_points=4)
    roi_px = _collect_points(frame, "Click belt ROI polygon (>=3 pts), press ENTER when done", max_points=None)
    line_px = _collect_points(frame, "Click 2 endpoints of the count line", max_points=2)

    H = compute_a4_homography(a4_px, target_size=target_size)
    bc = BeltCalibration(
        H=H,
        roi_poly_px=np.asarray(roi_px, dtype=np.float64),
        count_line_px=np.asarray(line_px, dtype=np.float64),
        count_line_X=0.0,
        fps_hint=fps,
    )
    cfg = load_config(base_config) if base_config else load_config()
    cfg.calib.a4_length_m, cfg.calib.a4_width_m = target_size
    bc.write_to_config(cfg.calib)
    out = Path(out_yaml)
    save_config(cfg, out)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.calibrate")
    parser.add_argument("--video", default=None, help="Input video or image path")
    parser.add_argument("--auto-sim", default=None, help="Simulator gt.json path for headless auto-calibration")
    parser.add_argument("--config", default=None, help="Base config YAML to merge onto")
    parser.add_argument("--out", required=True, help="Output calibrated YAML path")
    parser.add_argument("--target-size", nargs=2, type=float, default=[0.297, 0.210], metavar=("W", "H"))
    parser.add_argument("--frame-idx", type=int, default=0, help="Frame index to grab for UI calibration")
    args = parser.parse_args(argv)

    if args.auto_sim:
        out = calibrate_from_sim_gt(args.auto_sim, args.config, args.out)
    elif args.video:
        out = calibrate_interactive(args.video, args.config, args.out, tuple(args.target_size), args.frame_idx)
    else:
        raise SystemExit("Provide either --video or --auto-sim")
    print(f"Saved calibrated config to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
