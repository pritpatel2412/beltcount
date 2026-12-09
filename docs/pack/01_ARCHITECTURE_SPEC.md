# 01 — Architecture Spec: Belt-Frame Ledger

Rule: **Python owns all deterministic logic** (calibration, odometry, association, counting, state machine, reconciliation). Models do **detection only**.

## 1. Pipeline
```
Capture thread (RTSP/file; drop-oldest queue; real timestamps)
  → Preprocess (resize ≤1280x720, grayscale, Sobel-gradient image)
  → [A] BeltMotion: LK features in belt ROI → rectify via H → robust ΔX → v_belt, S(t)
  → [B] Detector (YOLO26n ONNX | HSV+CC backend) every `det_stride` frames
  → [C] Ledger: associate in belt frame, confirm, predict, count, per-object speed
  → [D] Flux counter (independent) + Reconciler
  → [E] BeltState machine + Analytics
  → HUD renderer + JSONL events + metrics
```
`dt` always from real frame timestamps (`CAP_PROP_POS_MSEC` for files, `time.monotonic()` for live). Never assume nominal FPS.

## 2. Calibration (`calibrate.py`)
- Input: first frame. User clicks **4 corners of an A4 sheet (0.297 × 0.210 m)** lying flat on belt, order: TL, TR, BR, BL; long edge = along belt travel (flag `--target-size W H` to override).
- `H = cv2.getPerspectiveTransform(px4, metres4)` → maps pixel → belt-plane metres `(X, Y)`.
- User then clicks polygon = **belt ROI** and 2 points defining **count line** (stored as X_c in rectified coords) and optionally a "gate" band.
- Axis alignment: during first RUNNING seconds, rotate rectified frame so +X = mean flow direction (`belt_axis_rad`). Persist in `configs/<camera>.yaml`.
- Output YAML: `H` (3×3), `roi_poly`, `count_line_X`, `belt_axis_rad`, `L_nominal` (auto = median object length after warm-up), `fps_hint`.

## 3. Belt motion estimator (`belt_motion.py`)
Primary:
1. Gradient image `G = |Sobel_x| + |Sobel_y|` normalised (illumination-robust).
2. Shi–Tomasi features in ROI (mask out detector boxes is **not** needed; objects move with belt). Target 150–400 pts; re-seed when < 60.
3. `cv2.calcOpticalFlowPyrLK` prev→curr; forward-backward check (< 1 px).
4. Map both endpoints through `H` + axis rotation → per-point ΔX, ΔY.
5. Robust aggregate: median of ΔX, RANSAC/MAD reject (people/hands in ROI are outliers). `conf = inlier_ratio × min(1, n/100)`.
6. `v_raw = ΔX/dt`; filter: median-of-5 → EMA(α=0.4). Keep `v_belt` signed (negative = reverse).
7. Odometer: `S += ΔX_filtered` (metres, signed).

Fallbacks (ordered, pick by `conf`):
- F1 `cv2.phaseCorrelate` on Hanning-windowed gradient ROI (rectified top-view patch).
- F2 median velocity of confirmed ledger entries.
- F3 hold last v with exponential confidence decay; flag `LOW_TEXTURE`.

Light handling: track mean luma of ROI; if |Δ| > 25 levels in < 1 s → flag `LIGHT_CHANGE`, freeze detector threshold adaptation for 1 s, re-seed features. Optional CLAHE on grayscale before gradients.

## 4. Belt state machine (`belt_state.py`)
States: `RUNNING`, `SLOW`, `STOPPED`, `REVERSED`, `UNKNOWN` (low conf).
- `v_nom` = median |v| over first 5 s of RUNNING (or `--v-nominal`).
- Schmitt thresholds: STOPPED enter `|v| < 0.05·v_nom` for ≥ 0.4 s; exit `> 0.15·v_nom` for ≥ 0.2 s. SLOW: `< 0.6·v_nom`. REVERSED: `v < −0.1·v_nom` for ≥ 0.3 s.
- Emits events with timestamps and durations (downtime log).
- While STOPPED: odometer frozen, ghost timers paused, counting disabled (no spurious crossings).

## 5. Detector backends (`detectors/`)
Common protocol: `detect(frame) -> list[Det(x1,y1,x2,y2,conf,cls)]`.
- `yolo26_onnx.py`: `yolo26n.onnx` via onnxruntime CPU (`imgsz=640` or 480), NMS-free output. Optional INT8 / OpenVINO.
- `hsv_cc.py`: HSV threshold + connected components for coloured objects / synthetic sim.
- (Could) fine-tuned weights path via config.
Choose objects COCO knows (bottles, cups, oranges/apples) for zero-training, **or** high-contrast coloured boxes via `hsv_cc`. Fine-tune only if time remains.
`det_stride` (default 1). Between detections the ledger **predicts exactly** via `b + S(t)`.

## 6. Ledger (`ledger.py`) — core
Entry: `{id, cls, b, y, len, first_t, last_seen_t, hits, miss, counted, split, v_hist[(t,X)], state}`.
Per detection: contact point = bbox bottom-centre → `(X, Y)` via `H` → `b_det = X − S(t)`.

Association (each detection frame):
- `X_pred_i = b_i + S(t)`. Cost `c_ij = |b_det_j − b_i|/σ_b + λ·(1 − IoU(box_j, box_i_shifted)) + μ·[cls≠]`, `σ_b = 0.35·L_nom`, `λ=0.5`, `μ=1`.
- Gate `|Δb| < max(0.5·L_nom, 0.03 m)` and `|ΔY| < 0.5·W_obj`.
- `scipy.optimize.linear_sum_assignment`.
Lifecycle:
- New entry on unmatched det with `conf ≥ τ_new` seen ≥ `M=3` consecutive detection frames (`M=2` if stride>1). Until confirmed: tentative, not countable.
- Ghost expiry: entry in FOV (`X_pred ∈ ROI`) unseen > `T_ghost` (0.8 s of *running* time) → delete if not counted, mark `lost` if counted.
- Exit: `X_pred > X_roi_max + margin` → archive.
Counting:
- When `X_pred` crosses `count_line_X` upward and entry confirmed and `last_seen_t` within `T_ghost` → `counted=True`, `count += 1`, log event with snapshot. **Prediction-driven: no detection required at the crossing instant.**
- Reverse crossing (belt REVERSED): decrement only if `counted` and config `net_count=true`; always log `reverse_cross`.
Object speed:
- Per entry store `(t, X_img)`; linear regression over window = max(0.5 s, 4 samples) → `v_obj` (m/s). Report at crossing and live.
- `slip = v_obj − v_belt`. If `|slip| > 0.15·v_nom` for > 0.5 s while RUNNING → `SLIP/JAM` event.

## 7. Touching / overlapping objects
- Splitter: for a det with `len_X > 1.5·L_med(cls)` → `k = round(len_X / L_med)` pseudo-dets evenly spaced, `split=true`, `conf×0.8`. Persist split flag in entry.
- Flux counter (independent of IDs): at count line, accumulate `ΔS` while any det box overlaps line band → contiguous run length `R` (m) → `n_run = max(1, round(R / L_med))`. `N_flux = Σ n_run`.
- Reconciler: every closed run compares ledger count in the same run vs `n_run`. If equal → `conf=high`. If differ → trust rule: prefer flux when ledger undercounts a long single blob; prefer ledger when flux overcounts due to gaps; log `RECONCILE` event with both values; expose `count_conf ∈ {high, med, low}`.
- Optional: `yolo26n-seg` backend for mask-based splitting (COULD).

## 8. Analytics (`analytics.py`)
Throughput (objects/min, 30 s and 5 min windows), belt utilisation % (time RUNNING / total), stops (start, duration), mean spacing, `--expected N`: alert `SHORTFALL`/`OVERAGE` at end or when threshold passed.

## 9. HUD & outputs
HUD (top-left): COUNT (conf badge), BELT v (m/s + state), per-object boxes with `id`, `v cm/s`, slip colour (green/amber/red), count line, ROI, FPS + per-stage ms, flags (`LIGHT_CHANGE`, `LOW_TEXTURE`, `SPLIT`). Bottom: sparkline of belt speed (last 30 s) and cumulative count.
Outputs per run: `out/run_<ts>/annotated.mp4`, `events.jsonl`, `per_frame.csv` (t, v_belt, S, state, count, n_tracks, ms_*), `summary.json`.

JSONL event schema: `{"t":float,"type":"COUNT|STATE|SLIP|RECONCILE|FLAG|CROSS_REV","id":int?,"count":int,"v_obj":float?,"v_belt":float,"conf":"high|med|low","frame":int}`.

## 10. Edge cases table (each needs a test)
| Case | Expected behaviour |
|---|---|
| Belt stop mid-stream, objects sit under line | No new counts; resume without double count |
| Stop/start repeatedly (10×) | Count unchanged by stops |
| Belt slow-down to 30% | State SLOW, speeds scale, count intact |
| Reverse 2 s then forward | `net_count` consistent, events logged |
| Two touching objects → one box | Splitter + flux agree → count +2 |
| Detector misses object for 8 frames incl. at line | Counted once via prediction |
| Same object re-detected after occlusion | Same id via `b` match, no double count |
| Brightness ramp ±60 levels | v_belt error < 5 %, no count change |
| 5 FPS input | Count error within target (see 03) |
| Hand enters ROI | Outliers rejected; belt v stable |
| Empty belt, no objects 10 s | v_belt still tracked (texture) |
| Plain featureless belt | Falls to F1/F2, `LOW_TEXTURE` flag |
