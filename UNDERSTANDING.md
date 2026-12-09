# System Understanding (`UNDERSTANDING.md`)

## 1. Goal, Outputs & Definition of Done
- **Goal**: Build `beltcount`, a CPU-only, real-time conveyor counter robust to speed ramps, stops, reversals, touching objects, lighting shifts, low-FPS CCTV (5–15 FPS), and detector dropouts.
- **3 Live Outputs**: (1) **Count** (confirmed + reconciled, with confidence badge `high|med|low` and `--expected N` alert), (2) **Belt speed** `v_belt` (m/s, signed, + state `RUNNING|SLOW|STOPPED|REVERSED|UNKNOWN`), (3) **Per-object speed** `v_obj` (m/s at crossing & live, + `slip` flag).
- **Form Done Criteria**: `pytest -q` green; `python -m eval.run_eval --all` generates measured tables/plots under `results/`; annotated HUD video + `events.jsonl` + `summary.json` produced on real `clip2_test.mp4` (never tuned on); repo zip < 100 MB (no committed weights/videos); human writes own-words answers.

## 2. Core Idea & Key Equations
- **Homography + Axis Alignment**: A4 sheet (`0.297 x 0.210 m`) calibrates pixel -> belt-plane `(X, Y)` via `H`, rotated by `-belt_axis_rad` so `+X` = belt travel.
- **Belt Odometer**: Gradient-image (`|Sobel_x| + |Sobel_y|`) Shi-Tomasi + LK flow with forward-backward + MAD/RANSAC outlier rejection (ignoring hands) -> `v_belt` (median-5 -> EMA) and signed displacement `S(t) = sum(Delta_X_filtered)`. Fallbacks: F1 phase correlation, F2 median confirmed ledger `v`, F3 decayed hold (`LOW_TEXTURE`).
- **Belt-Frame Ledger**: Rectify bbox bottom-centre -> `X_img`. Anchor identity in belt coordinates: `b = X_img - S(t)`. Between detections (or during dropouts), **prediction-driven counting** fires once when `X_pred = b + S(t)` crosses `count_line_X` while confirmed & non-ghost.
- **Object Speed & Slip**: Linear regression on `(t, X_img)` over `max(0.5 s, 4 samples)` -> `v_obj`; `slip = v_obj - v_belt_win` (same-window `S(t)` slope = `db/dt`) triggers `SLIP/JAM` when `|slip| > 0.15 * v_nom` for `> 0.5 s`.
- **Dual-Counter Reconciliation**: Independent **flux counter** integrates `Delta_S` across line-overlapping detections -> run length `R` -> `n_run = max(1, round(R / L_med))`. **Reconciler** compares ledger vs flux per closed run to emit `RECONCILE` and `count_conf`.

## 3. Module Map (File -> Responsibility -> Inputs / Outputs)
- `beltcount/calib.py`, `tools/calibrate.py`: A4 homography, ROI poly, count line, axis rotation -> `CameraCalib` (`configs/*.yaml`).
- `beltcount/capture.py`: Threaded RTSP/file reader (drop-oldest queue, real `dt`) -> `(frame, t_sec, frame_idx)`.
- `beltcount/belt_motion.py`: Sobel LK+RANSAC + F1–F3 fallbacks + luma monitor -> `(v_belt, dS, S, conf, flags)`.
- `beltcount/belt_state.py`: Hysteresis FSM (`RUNNING/SLOW/STOPPED/REVERSED/UNKNOWN`) -> `(state, v_nom, state_events)`.
- `beltcount/detectors/{base.py,yolo26_onnx.py,hsv_cc.py}`: Common `detect(frame) -> list[Det(x1,y1,x2,y2,conf,cls)]`.
- `beltcount/ledger.py`: Belt-frame Hungarian association, confirmation, ghost expiry, prediction count, `v_obj`, `slip`, 1D splitter -> `(tracks, count, events)`.
- `beltcount/flux.py` & `beltcount/reconcile.py`: Line-band run integrator + ledger/flux arbitrator -> `(flux_count, reconciled_count, count_conf, events)`.
- `beltcount/analytics.py`, `beltcount/events.py`, `beltcount/hud.py`, `beltcount/pipeline.py`, `beltcount/run.py`: Orchestration, OEE-lite throughput/stops/`--expected N`, HUD render, CSV/JSONL/JSON writers.
- `sim/belt_sim.py`, `baselines/bytetrack_line.py`, `eval/{metrics.py,run_eval.py,plots.py}`: Synthetic stress suite, baseline A, automated metrics & PNG plots.

## 4. Phase Plan (MoSCoW) & Commit Sequence
- **Step 0 (Gate)**: `UNDERSTANDING.md`, `DECISIONS.md`, `ENV.md`, `docs/pack/`, `STATUS.md`, `.gitignore` -> Commit 1 (`docs:`).
- **Phase 0 (MUST)**: Package scaffold, config dataclasses, `events.py`, `.venv` setup -> Commit 2 + tag `phase-0`.
- **Phase 1 (MUST)**: `sim/belt_sim.py` + 8 scenarios (`scenarios.yaml`) + `gt.json` -> Commits 3–4 + tag `phase-1`.
- **Phase 2 (MUST)**: `calib.py`, `tools/calibrate.py`, `belt_motion.py`, `belt_state.py` + tests -> Commits 5–7 + tag `phase-2`.
- **Phase 3 (MUST)**: `tools/export_onnx.py`, `yolo26_onnx.py`, `hsv_cc.py`, `bench_stages.py` -> Commit 8 + tag `phase-3`.
- **Phase 4 (MUST)**: `ledger.py` (association, prediction count, `v_obj`, `slip`) + edge-case tests -> Commits 9–10 + tag `phase-4`.
- **Phase 5 (MUST)**: `capture.py`, `hud.py`, `pipeline.py`, `run.py` + e2e sim/real outputs -> Commit 11 + tag `phase-5`.
- **Phase 6 (SHOULD)**: Touching splitter, `flux.py`, `reconcile.py` + tests -> Commit 12 + tag `phase-6`.
- **Phase 7 (SHOULD)**: `baselines/bytetrack_line.py`, `eval/` (24-video matrix, Pareto, ablations) -> Commits 13–14 + tag `phase-7`.
- **Phase 8–9 (SHOULD)**: `analytics.py` + `--expected` (Phase 8); INT8/OpenVINO bench (Phase 9, cut first if behind) -> Tags `phase-8`, `phase-9`.
- **Phase 10 (MUST)**: Technical `README.md`, Mermaid diagram, `scripts/`, sample outputs -> Tag `phase-10`.

## 5. Top 8 Risks & Mitigations
1. **Featureless belt**: Plain surface fails LK tracking -> Sobel gradients + F1 `phaseCorrelate` + F2 ledger velocity + F3 decay + `LOW_TEXTURE` flag.
2. **Perspective parallax on object tops**: Tall objects shift bottom-centre bbox vs true base -> Keep test objects low-profile, use bottom-centre contact point, note `v_obj` cancels constant offset; document caveat.
3. **Low FPS (5 FPS)**: Large pixel jumps & fewer samples -> Belt-frame association (`Delta_b ~ 0`), `M=2` when `stride > 1`, allow 1 miss in tentative confirmation (`DECISIONS #7`).
4. **CPU budget (>= 15 FPS @ 720p stride 1)**: `i5-1335U` FP32 `imgsz=640` may sit near 12–20 FPS -> Support `imgsz=480`, `det_stride=2–3` with exact belt prediction, INT8/OpenVINO bench; measure honestly.
5. **Real-clip GT quality**: Clock/count errors in manual filming -> Wait for `samples/real/`, verify with `tools/annotate_counts.py` + marked-distance timing; never tune on `clip2_test`.
6. **`yolo26n` ONNX shape / PyTorch download**: Untested export schema & multi-GB CUDA pip wheels -> Install CPU-only `torch`, verify `yolo26n` in Phase 3, support `(1,N,6)` and `(1,4+C,N)` fallback (`DECISIONS #8`).
7. **Touching objects & `L_med` drift**: Early merged boxes inflate `L_med` -> Seed `L_nominal` from config or median of single boxes; only split along X (`len_X > 1.5 * L_med`); cross-check with `flux.py` (`DECISIONS #9`).
8. **5 FPS 8-frame blackout vs `T_ghost`**: 8 frames @ 5 FPS = 1.6 s > `T_ghost=0.8 s` -> Set `ghost_s=0.85` for 10 FPS boundary and report 5 FPS blackout behavior honestly (`DECISIONS #7`).

## 6. Key Assumptions (-> `DECISIONS.md`)
- `#1` Python 3.11 `.venv` via `uv` (`>=3.11,<3.13`); `#2` `origin` stays unset until URL given; `#3` docs moved to `docs/pack/`; `#4` `beltcount/run.py` CLI & `scripts/` canonical; `#5` `count_line_X` recomputed from `count_line_px` after `belt_axis_rad`; `#6` `slip` compares same-window `S(t)` slope; `#7` `ghost_s=0.85` & 1-miss tentative tolerance; `#8` `hsv_cc` for sim, `yolo26n` for COCO/bench; `#9` 1D touching split along X; `#10` paired eval detection cache.

## 7. Doc Inconsistencies & Feasibility Assessment
- **Inconsistencies resolved**: `02` says Python 3.11 (host is 3.12.1 + `uv` 3.11); `02` omits `beltcount/run.py` and conflicts with Phase 10 on `tools/` vs `scripts/`; `01` §2 rotates `belt_axis_rad` after storing `count_line_X` (`DECISIONS #5`); `03` expects `yolo26n` on `sim` (`hsv_cc` is required for colored sim boxes, `DECISIONS #8`); `make eval` fails natively on Windows (`python -m eval.run_eval --all`).
- **Honest Feasibility**: Full MUST+SHOULD suite is **feasible** by Sat 12 Dec night on this 12-thread i5-1335U. Main external bottleneck is receiving real clips (`clip1_tune`, `clip2_test`) + GT CSVs + GitHub remote URL from the human.
