# `beltcount` — Belt-Frame Real-Time Conveyor Counter

Real-time, CPU-only conveyor belt object counter measuring **net item count**, **signed belt speed (`m/s`)**, and **per-object speed (`m/s`)** from standard off-angle CCTV feeds.
By integrating optical-flow belt displacement into an odometer `S(t)` and anchoring object identities in belt coordinates `b = X_img - S(t)`, counting and tracking stay invariant across stops, speed ramps, reversals, lighting shifts, low FPS (5–15 FPS), and multi-frame detector blackouts.
A second, ID-free line-flux counter and length-based splitter cross-check touching blobs and emit live confidence badges, OEE-lite utilization metrics, and `--expected N` dispatch alerts.

![beltcount HUD Preview](samples/out/hud_preview.png)

## Quickstart

```bash
# 1. Create virtual environment and install dependencies (Python 3.11+)
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt

# 2. Export YOLO26n ONNX weights (weights/*.onnx are gitignored)
bash scripts/fetch_weights.sh 640 weights/yolo26n.onnx

# 3. Calibrate 4 corners of an A4 sheet (0.297 x 0.210 m), ROI, and count line
python -m tools.calibrate --video path/to/clip.mp4 --config configs/demo_cam.yaml --out configs/my_cam.yaml

# 4. Run real-time counting + HUD + JSONL/CSV/summary outputs (headless optional)
python -m beltcount.run --video path/to/clip.mp4 --config configs/my_cam.yaml --expected 50 --headless --save out/
```

For synthetic verification without camera hardware:
```bash
python -m sim.belt_sim --scenario stop_start --out samples/sim/
python -m tools.calibrate --auto-sim samples/sim/stop_start_25fps_gt.json --out results/tmp/sim.yaml
python -m beltcount.run --video samples/sim/stop_start_25fps.mp4 --config results/tmp/sim.yaml --expected 72 --headless --save out/
```

## Method

1. **Calibration (`beltcount/calib.py`, `tools/calibrate.py`)**: Maps 4 clicked corners of a flat A4 sheet (`0.297 × 0.210 m`) via `H = cv2.getPerspectiveTransform(...)` to metric `(X, Y)` belt coordinates, rotated by `-belt_axis_rad` so `+X` aligns with belt travel.
2. **Belt Odometer (`beltcount/belt_motion.py`)**: Tracks Shi–Tomasi corners on illumination-normalized Sobel gradient images (`|Sobel_x| + |Sobel_y|`) with forward-backward LK flow (`< 1 px`) and MAD outlier rejection (hands/people). Integrates `S(t) = Σ ΔX_filtered` and falls back through `F1` Hanning phase correlation, `F2` confirmed ledger velocity, and `F3` exponential decay (`LOW_TEXTURE`).
3. **Belt-Frame Ledger (`beltcount/ledger.py`)**: Anchors each object's bbox bottom-centre contact point as `b = X_img - S(t)`. Associates detections with `scipy.optimize.linear_sum_assignment` on `Δb`, predicted shifted IoU, and class. **Prediction-driven counting** fires when `X_pred = b + S(t)` crosses `count_line_X` while confirmed and non-ghost — even with zero detections at the line.
4. **Object Speed & Slip**: Estimates `v_obj` via OLS regression on `(t, X_img)` over `max(0.5 s, 4 samples)` (reset across `STOPPED` intervals) and computes `slip = v_obj - v_belt_win` (`db/dt`) over the identical window to avoid false ramp alerts.
5. **Touching Splitter & Flux Reconciler (`beltcount/flux.py`, `beltcount/reconcile.py`)**: Splits merged blobs exceeding `1.5 × L_med` along belt X, runs an independent ID-free occupancy integrator (`n_run = max(1, round(R / L_med))`) across the line band, and arbitrates ledger vs flux discrepancies (`count_conf ∈ {high, med, low}`).

```mermaid
flowchart LR
    CAP["FrameCapture (RTSP/File, real dt)"] --> PREP["Preprocess (<=720p, Sobel Grad)"]
    PREP --> MOT["BeltMotionEstimator (LK+RANSAC, F1-F3) -> v_belt, S(t)"]
    MOT --> STATE["BeltStateMachine (RUNNING/SLOW/STOPPED/REVERSED)"]
    PREP --> DET["Detector (YOLO26n ONNX | HSV+CC, stride k)"]
    DET --> SPLIT["Touching Splitter (len_X > 1.5 L_med)"]
    MOT --> LED["BeltLedger (b = X_img - S(t), predict cross, v_obj, slip)"]
    STATE --> LED
    SPLIT --> LED
    DET --> FLUX["FluxCounter (line occupancy integral dS)"]
    MOT --> FLUX
    STATE --> FLUX
    LED --> REC["CountReconciler -> count, count_conf"]
    FLUX --> REC
    REC --> ANA["BeltAnalytics (30s/5m opm, util %, expected alert)"]
    ANA --> OUT["HUD MP4 + events.jsonl + per_frame.csv + summary.json"]
```

## Results (Measured on `13th Gen Intel Core i5-1335U`, 120 s Synthetic Stress Suite)

Reproduced via `python -m eval.run_eval --all --workers 4` (`798.3 s` wall time; commit `4c886e7`; full tables in [`results/metrics.md`](results/metrics.md)). Baseline **A** uses Ultralytics `BYTETracker` + pixel-space line crossing on identical per-frame `hsv_cc` detections.

| Scenario | FPS | GT | A Err (%) | A Belt MAPE | B Err (%) | B Belt MAPE | B Obj MAPE |
|---|---:|---:|---:|---:|---:|---:|---:|
| `regular` | 25 / 10 / 5 | 77 | 0.0% / 0.0% / 100.0% | 4.05% / 2.68% / 95.54% | **0.0% / 0.0% / 2.6%** | **0.68% / 0.17% / 0.17%** | 1.37% / 1.23% / 1.25% |
| `uneven` | 25 / 10 / 5 | 101 | 0.0% / 0.0% / 100.0% | 4.42% / 2.98% / 95.69% | **0.0% / 0.0% / 1.0%** | **0.58% / 0.22% / 0.61%** | 1.64% / 1.44% / 1.51% |
| `touching` | 25 / 10 / 5 | 95 | 31.6% / 31.6% / 76.8% | 8.30% / 6.41% / 44.83% | **0.0% / 0.0% / 8.4%** | **0.45% / 0.16% / 7.13%** | 1.21% / 1.22% / 4.80% |
| `ramp` | 25 / 10 / 5 | 63 | 0.0% / 0.0% / 61.9% | 7.99% / 3.91% / 40.91% | **0.0% / 0.0% / 0.0%** | **1.30% / 0.80% / 1.28%** | 1.56% / 1.57% / 1.39% |
| `stop_start` | 25 / 10 / 5 | 72 | 0.0% / 0.0% / 90.3% | 5.82% / 3.33% / 84.67% | **0.0% / 0.0% / 2.8%** | **0.71% / 0.39% / 2.60%** | 2.35% / 3.85% / 5.29% |
| `reverse` | 25 / 10 / 5 | 79 | 0.0% / 0.0% / 100.0% | 4.09% / 2.66% / 93.06% | **0.0% / 0.0% / 1.3%** | **0.77% / 0.27% / 0.90%** | 2.66% / 2.29% / 1.99% |
| `light` | 25 / 10 / 5 | 77 | 0.0% / 0.0% / 100.0% | 3.93% / 2.50% / 96.38% | **0.0% / 0.0% / 1.3%** | **0.56% / 0.27% / 0.14%** | 1.21% / 1.02% / 1.13% |
| `detector_dropout` | 25 / 10 / 5 | 77 | 0.0% / **2.6%** / 100.0% | 10.87% / 11.73% / 96.08% | **0.0% / 3.9% / 32.5%** | **0.84% / 0.29% / 0.25%** | 1.67% / 1.91% / 1.65% |

- **Honest failure analysis**: At 10 FPS on `detector_dropout`, `B` missed `3/77` (`3.9%`) vs `A`'s `2/77` (`2.6%`) when `25%` random drops stacked onto an `8`-frame (`0.8 s`) blackout near `ghost_s = 0.85 s`. At 5 FPS (`dt = 0.2 s`), an `8`-frame blackout spans `1.60 s > 0.85 s`, causing `32.5%` undercount in `B` while ByteTrack `A` collapsed completely across all 8 scenarios (`91.1%` mean error vs `6.2%` for `B`).
- **Ablations** ([`results/metrics.md`](results/metrics.md)): Removing flux (`B1`) degrades `touching` error from `0.0%` to `31.6%`; removing prediction counting (`B2`) degrades `detector_dropout` from `0.0%` to `26.0%` (25 FPS) and `3.9%` to `49.4%` (10 FPS); associating in pixel space (`B3`) degrades `detector_dropout` to `58.4%` error and `506` ID switches at 10 FPS.

| FPS Robustness | Compute Pareto (`det_stride ∈ {1,2,3,5}`) |
|---|---|
| ![FPS Robustness](results/fps_robustness.png) | ![Compute Pareto](results/pareto.png) |

## Edge & CPU Performance Notes

Measured on `13th Gen Intel(R) Core(TM) i5-1335U` (CPU-only, `720p`, [`results/timing.md`](results/timing.md) & [`results/edge_bench.md`](results/edge_bench.md)):

| Stage / Variant | Median (ms) | p95 (ms) | Notes |
|---|---:|---:|---|
| `motion` (Sobel LK+MAD) | 14.00 | 19.71 | Lazy F1 fallback |
| `state` + `ledger` | 0.02 | 0.03 | Deterministic pure Python/NumPy |
| `hud` | 1.27 | 2.16 | Slice-blended overlays + 30s sparklines |
| `detect_hsv_cc` | 4.52 | 5.25 | Total `32.27 FPS` end-to-end incl. video encode ([`samples/out/summary.json`](samples/out/summary.json)) |
| `detect_yolo26n_640` (FP32, 9.98 MB) | 45.63 | 48.26 | `~16.4 FPS` stride 1; `~34.2 FPS` amortized at `stride=3` (`0.0%` sim error) |
| `detect_yolo26n_480` (FP32, 9.91 MB) | 26.85 | 28.61 | `~23.7 FPS` stride 1 (`1.66x` faster than 640) |
| `yolo26n` INT8 QDQ (`640` / `480`) | 48.65 / 27.81 | 65.55 / 32.13 | `3.02 MB / 2.95 MB` (`3.3x` smaller); `0` held-out count delta (`bus.jpg`, `zidane.jpg`) |

## Limitations & Extensions

- **Calibration & planar assumption**: Homography `H` is valid on the belt plane (`Z = 0`), using bbox bottom-centre contact points; tall 3D objects viewed at steep angles experience slight apparent length stretch, though `v_obj` cancels constant parallax offsets.
- **Synthetic vs real detector**: Synthetic benchmarks validate deterministic odometry, ledger, splitter, flux, and reconciler logic using `hsv_cc`; real-clip evaluation (`samples/real/clip1_tune.mp4`, `clip2_test.mp4`) and real `yolo26n` accuracy metrics are pending user-recorded footage per [`docs/pack/04_RECORDING_PROTOCOL.md`](docs/pack/04_RECORDING_PROTOCOL.md).
- **Touching assumption**: `split_touching_dets` assumes 1D contact along the travel axis (`len_X > 1.5 * L_med`); side-by-side touching across belt width requires mask/instance segmentation (`yolo26n-seg`).
- **Extending**: Add custom ONNX models via `detector.model_path` & `detector.classes`, or convert raw smartphone clips to 720p/10fps CCTV test clips via `bash scripts/make_cctv_clip.sh raw.mp4 cctv.mp4 10`.
