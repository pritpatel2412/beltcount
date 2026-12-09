"""Benchmark median and p95 ms/frame per pipeline stage on CPU."""

from __future__ import annotations

import argparse
import os
import platform
import time
from pathlib import Path
from typing import Callable, Sequence

import cv2
import numpy as np

from beltcount.belt_motion import BeltMotionEstimator, compute_gradient_image
from beltcount.belt_state import BeltStateMachine
from beltcount.calib import BeltCalibration
from beltcount.config import DetectorConfig
from beltcount.detectors.hsv_cc import HsvCcDetector
from beltcount.detectors.yolo26_onnx import Yolo26OnnxDetector
from sim.belt_sim import build_camera_homography


def _bench(fn: Callable[[], object], frames: list[np.ndarray] | None = None, warmup: int = 5, iters: int = 40) -> tuple[float, float]:
    times_ms: list[float] = []
    for _ in range(warmup):
        fn()
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    return float(np.median(arr)), float(np.percentile(arr, 95.0))


def _load_sample_frames(video_path: str | None, n_frames: int = 40, skip: int = 45) -> list[np.ndarray]:
    if video_path and Path(video_path).exists():
        cap = cv2.VideoCapture(video_path)
        if skip > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, skip)
        frames: list[np.ndarray] = []
        while len(frames) < n_frames:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
        cap.release()
        if frames:
            return frames
    rng = np.random.default_rng(7)
    base = rng.integers(40, 90, (720, 1280, 3), dtype=np.uint8)
    cv2.rectangle(base, (420, 260), (540, 380), (30, 140, 235), -1)
    cv2.rectangle(base, (720, 270), (830, 390), (210, 145, 25), -1)
    return [base.copy() for _ in range(n_frames)]


def run_benchmark(
    video_path: str | None = "samples/sim/stop_start_25fps.mp4",
    onnx_path: str = "weights/yolo26n.onnx",
    imgsz: int = 640,
    iters: int = 40,
) -> dict[str, tuple[float, float]]:
    """Measure per-stage median and p95 latency in milliseconds."""
    frames = _load_sample_frames(video_path, n_frames=max(10, iters))
    M = build_camera_homography()
    H = np.linalg.inv(M)
    H /= H[2, 2]
    roi = cv2.perspectiveTransform(np.array([[[0.1, 0.04], [1.5, 0.04], [1.5, 0.46], [0.1, 0.46]]]), M)[0]
    line = cv2.perspectiveTransform(np.array([[[0.8, 0.04], [0.8, 0.46]]]), M)[0]
    cal = BeltCalibration(H=H, roi_poly_px=roi, count_line_px=line, count_line_X=0.80)
    roi_mask = cal.roi_mask(frames[0].shape[0], frames[0].shape[1])

    motion = BeltMotionEstimator(cal)
    sm = BeltStateMachine(v_nominal=0.36)
    hsv = HsvCcDetector(roi_mask=roi_mask)

    idx = {"i": 0}

    def _next_frame() -> np.ndarray:
        fr = frames[idx["i"] % len(frames)]
        idx["i"] += 1
        return fr

    results: dict[str, tuple[float, float]] = {}
    results["preprocess_grad"] = _bench(lambda: compute_gradient_image(_next_frame(), roi_mask), iters=iters)
    results["belt_motion"] = _bench(lambda: motion.step(_next_frame(), idx["i"] * 0.04), iters=iters)
    results["belt_state"] = _bench(lambda: sm.step(idx["i"] * 0.04, 0.36, 0.9, "LK", 0.36), iters=iters)
    results["detect_hsv_cc"] = _bench(lambda: hsv.detect(_next_frame()), iters=iters)

    det_hsv_boxes = hsv.detect(frames[0])
    print(f"CPU: {platform.processor()} ({os.cpu_count()} logical cores)")
    print(f"Sample HSV detections on frame 0: {len(det_hsv_boxes)} boxes")

    if Path(onnx_path).exists():
        yolo = Yolo26OnnxDetector(DetectorConfig(backend="yolo26_onnx", model_path=onnx_path, imgsz=imgsz))
        results[f"detect_yolo26n_{imgsz}"] = _bench(lambda: yolo.detect(_next_frame()), iters=iters)
        sample_img = frames[0]
        try:
            os.environ.setdefault("YOLO_CONFIG_DIR", str(Path("results/tmp/ultralytics").resolve()))
            import ultralytics

            bus_p = Path(ultralytics.__file__).resolve().parent / "assets" / "bus.jpg"
            if bus_p.exists():
                sample_img = cv2.imread(str(bus_p))
        except ImportError:
            pass
        yolo_boxes = yolo.detect(sample_img)
        print(f"Sample YOLO26n ({imgsz}) detections on COCO sample: {len(yolo_boxes)} boxes")
    else:
        print(f"ONNX model not found at {onnx_path}; skipping YOLO benchmark.")

    print("\nStage                 | median (ms) | p95 (ms)")
    print("----------------------|-------------|---------")
    for name, (med, p95) in results.items():
        print(f"{name:<21} | {med:11.2f} | {p95:8.2f}")
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.bench_stages")
    parser.add_argument("--video", default="samples/sim/stop_start_25fps.mp4")
    parser.add_argument("--onnx", default="weights/yolo26n.onnx")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--iters", type=int, default=40)
    args = parser.parse_args(argv)
    run_benchmark(args.video, args.onnx, args.imgsz, args.iters)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
