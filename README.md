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

Reproduced via `python -m eval.run_eval --all --workers 4` (`1368.1 s` wall time; full tables in [`results/metrics.md`](results/metrics.md)). **Provenance note**: all synthetic accuracy rows below use `hsv_cc (sim)` detections (`det_backend_used_for_detections = hsv_cc (sim)`) so `A-default`, `A-tuned` ([`configs/baseline_tuned.yaml`](configs/baseline_tuned.yaml)), and `B` receive identical detections and the same `calib.pixel_to_belt()` homography. Synthetic benchmarks validate deterministic tracking, odometry, flux, and reconciliation logic only; genuine `yolo26n` accuracy metrics require real footage (`samples/real/`).

| Scenario | FPS | GT | A-default Err (%) | A-tuned Err (%) | B Err (%) | B Belt MAPE | B Obj MAPE |
|---|---:|---:|---:|---:|---:|---:|---:|
| `regular` | 25 / 10 / 5 | 77 | 0.0% / 0.0% / 100.0% | 0.0% / 0.0% / 1.3% | **0.0% / 0.0% / 0.0%** | **0.68% / 0.17% / 0.14%** | 1.37% / 1.23% / 1.24% |
| `uneven` | 25 / 10 / 5 | 101 | 0.0% / 0.0% / 100.0% | 0.0% / 0.0% / 5.0% | **0.0% / 0.0% / 0.0%** | **0.58% / 0.22% / 0.18%** | 1.64% / 1.44% / 1.51% |
| `touching` | 25 / 10 / 5 | 95 | 31.6% / 31.6% / 76.8% | 31.6% / 31.6% / 35.8% | **0.0% / 0.0% / 0.0%** | **0.45% / 0.17% / 0.08%** | 1.21% / 1.22% / 1.23% |
| `ramp` | 25 / 10 / 5 | 63 | 0.0% / 0.0% / 61.9% | 0.0% / 0.0% / 0.0% | **0.0% / 0.0% / 0.0%** | **1.30% / 0.80% / 1.28%** | 1.56% / 1.57% / 1.39% |
| `stop_start` | 25 / 10 / 5 | 72 | 0.0% / 0.0% / 90.3% | 0.0% / 0.0% / 5.6% | **0.0% / 0.0% / 0.0%** | **0.71% / 0.39% / 1.79%** | 2.35% / 3.85% / 5.29% |
| `reverse` | 25 / 10 / 5 | 79 | 0.0% / 0.0% / 100.0% | 0.0% / 0.0% / 7.6% | **0.0% / 0.0% / 0.0%** | **0.77% / 0.27% / 0.74%** | 2.66% / 2.29% / 1.91% |
| `light` | 25 / 10 / 5 | 77 | 0.0% / 0.0% / 100.0% | 0.0% / 0.0% / 20.8% | **0.0% / 0.0% / 0.0%** | **0.56% / 0.27% / 0.13%** | 1.21% / 1.02% / 1.13% |
| `detector_dropout` | 25 / 10 / 5 | 77 | 0.0% / 2.6% / 100.0% | 1.3% / 2.6% / 79.2% | **0.0% / 0.0% / 1.3%** | **0.84% / 0.28% / 0.12%** | 1.67% / 1.89% / 2.07% |
| `phantom` | 25 / 10 / 5 | 77 | 0.0% / 0.0% / 98.7% | 0.0% / 0.0% / 3.9% | **0.0% / 0.0% / 0.0%** | **0.57% / 0.25% / 0.17%** | 1.54% / 1.38% / 1.36% |

- **Where `B` ties or has gaps (honest notes)**:
  - On non-touching, non-dropout scenarios at `25` and `10 FPS`, `A-default` and `A-tuned` tie `B` at `0.0%` count error (including `stop_start@25/10`).
  - On `detector_dropout@5`, `B` misses `1/77` (`1.3%`) vs `A-tuned` `61/77` (`79.2%`) and `A-default` `77/77` (`100.0%`).
  - `B` still incurs identity switches under heavy dropout (`IDSw = 8 / 14 / 7` on `detector_dropout` at `25/10/5 FPS`) and `2` ID switches on `reverse` and `phantom@5`.
- **Ablations** ([`results/metrics.md`](results/metrics.md)):
  - Flux counter needed for touching objects: `B1 no_flux` degrades `touching` error from `0.0%` to `31.6%` (`25/10 FPS`).
  - Prediction-driven counting needed under dropout: `B2 no_pred_count` degrades `detector_dropout` from `0.0%` to `26.0%` (`25 FPS`) and `49.4%` (`10 FPS`).
  - Belt-frame association cuts ID churn under dropout: `B3 pixel_assoc` increases `detector_dropout` ID switches from `8` → `122` (`25 FPS`) and `14` → `506` (`10 FPS`) with `25` and `45` count errors.
  - Belt speed accuracy in sim: `0.52%` mean MAPE at `>= 10 FPS` (`<= 1.30%` worst-case across all 9 scenarios).

![Headline Summary](results/summary_table.png)

| FPS Robustness | Compute Pareto (`det_stride ∈ {1,2,3,5}`) |
|---|---|
| ![FPS Robustness](results/fps_robustness.png) | ![Compute Pareto](results/pareto.png) |

## Edge & CPU Performance Notes

Measured on `13th Gen Intel(R) Core(TM) i5-1335U` (CPU-only, `720p`, [`results/timing.md`](results/timing.md) & [`results/edge_bench.md`](results/edge_bench.md)):

| Stage / Variant | Median (ms) | p95 (ms) | Notes |
|---|---:|---:|---|
| `motion` (Sobel LK+MAD + F1 guide) | 14.05 | 22.07 | F1-guided initial flow at low FPS |
| `state` + `ledger` | 0.02 | 0.03 | Deterministic pure Python/NumPy |
| `hud` | 1.58 | 3.24 | Slice-blended overlays + 30s sparklines |
| `detect_hsv_cc` | 4.44 | 6.73 | `18.5 ms` non-HUD / `~20.1 ms` full loop |
| `detect_yolo26n_640` (FP32, 9.98 MB) | 49.91 | 59.95 | Latency measured on `yolo26n.onnx` (640) |
| `detect_yolo26n_480` (FP32, 9.91 MB) | 26.77 | 30.68 | `40.8 ms` core stages @480 (`1.86x` faster det vs 640) |
| `yolo26n` INT8 QDQ (`640` / `480`) | 48.65 / 27.81 | 65.55 / 32.13 | `3.02 MB / 2.95 MB` (`3.3x` smaller); `0` held-out count delta (`bus.jpg`, `zidane.jpg`) |

## Limitations & Extensions

- **Calibration & planar assumption**: Homography `H` is valid on the belt plane (`Z = 0`), using bbox bottom-centre contact points; tall 3D objects viewed at steep angles experience slight apparent length stretch, though `v_obj` cancels constant parallax offsets.
- **Synthetic vs real detector**: Synthetic benchmarks validate deterministic odometry, ledger, splitter, flux, and reconciler logic using `hsv_cc`; real-clip evaluation (`samples/real/clip1_tune.mp4`, `clip2_test.mp4`) and real `yolo26n` accuracy metrics are pending user-recorded footage per [`docs/pack/04_RECORDING_PROTOCOL.md`](docs/pack/04_RECORDING_PROTOCOL.md).
- **Touching assumption**: `split_touching_dets` assumes 1D contact along the travel axis (`len_X > 1.5 * L_med`); side-by-side touching across belt width requires mask/instance segmentation (`yolo26n-seg`).
- **Extending**: Add custom ONNX models via `detector.model_path` & `detector.classes`, or convert raw smartphone clips to 720p/10fps CCTV test clips via `bash scripts/make_cctv_clip.sh raw.mp4 cctv.mp4 10`.
