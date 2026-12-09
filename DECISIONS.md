# Design & Engineering Decisions (`DECISIONS.md`)

All assumptions, doc conflict resolutions, and trade-offs are recorded here sequentially.

## #1 — Python Runtime & Virtual Environment (Step 0)
- **Context**: `02` specifies Python 3.11; host has system Python 3.12.1 and `uv` (`cpython-3.11.18` available).
- **Decision**: Create `.venv` using `uv venv .venv --python 3.11` in Phase 0 (falling back to 3.12 if download fails), and declare `requires-python = ">=3.11,<3.13"` in `pyproject.toml`.
- **Why**: Matches `02` strictly while remaining compatible with the host's Python 3.12 and keeping dependencies isolated from global editable packages.

## #2 — Git Remote & Push Handling (Step 0)
- **Context**: No GitHub repo URL has been supplied yet, `gh` is not logged in, and `credential.helper=manager` is active on Windows.
- **Decision**: Initialize `git init -b main` locally without adding a placeholder `github.com/<owner>` remote until the human provides the real URL; log `PUSH_BLOCKED` in `STATUS.md` and run `git push origin main --tags` as soon as `origin` is configured.
- **Why**: Pushing to an unauthenticated placeholder `github.com` URL with `credential.helper=manager` can block on an interactive Windows GUI login prompt.

## #3 — Doc Pack Location & Root Cleanliness (Step 0)
- **Context**: Step 0 requires committing the 7 doc files (`README.md`, `00`..`05`) under `docs/pack/`, while `06_ANTIGRAVITY_START_PROMPT.md` also sits in workspace root and Phase 10 needs root `README.md` for the project README.
- **Decision**: Move `README.md` and `00`..`05` plus `06_ANTIGRAVITY_START_PROMPT.md` into `docs/pack/` in the first commit.
- **Why**: Keeps the repository root clean for `beltcount` packaging and Phase 10's technical `README.md`.

## #4 — Entrypoints & Windows Script Compatibility (Step 0)
- **Context**: `02` CLI uses `python -m beltcount.run`, `02` layout omits `run.py`, `02` Phase 7 mentions `make eval`, and `02` layout vs Phase 10 disagree on `tools/make_cctv_clip.sh` vs `scripts/make_cctv_clip.sh`.
- **Decision**: Add `beltcount/run.py` as the CLI entrypoint; place shell scripts (`fetch_weights.sh`, `make_cctv_clip.sh`) canonically in `scripts/` (with PowerShell-compatible ffmpeg invocation notes in `scripts/README` or comments); use `python -m eval.run_eval --all` as the primary cross-platform eval command.
- **Why**: Windows lacks `make` and POSIX bash by default; one canonical location avoids duplicate scripts.

## #5 — Calibration Coordinate Frame & Axis Rotation Consistency (Step 0)
- **Context**: `01` §2 defines `H` from A4 corners (`0.297 x 0.210 m`), captures `count_line_X` during calibration, and then applies `belt_axis_rad` during the first RUNNING seconds.
- **Decision**: Persist `count_line_px` alongside `H` and `belt_axis_rad`. `pixel_to_belt()` applies `H` followed by 2D rotation `-belt_axis_rad`; whenever `belt_axis_rad` updates after initial motion warm-up, recompute `count_line_X` from `count_line_px` and persist the updated YAML.
- **Why**: Prevents coordinate mismatch between `count_line_X` and `S(t)` if the A4 sheet was not perfectly aligned with belt motion.

## #6 — Belt-Frame Equations & Window-Matched Slip Detection (Step 0)
- **Context**: `01` §6 defines `b = X_img - S(t)`, `v_obj` via regression over `max(0.5 s, 4 samples)`, and `slip = v_obj - v_belt`. During speed ramps, comparing a 0.5 s windowed `v_obj` against instantaneous `v_belt` introduces window-lag false positives.
- **Decision**: Explicitly treat `X_img` as rectified belt-axis position (metres). Report `v_obj` via OLS regression over `(t, X_img)` in the window, and compute `slip = v_obj - v_belt_win` where `v_belt_win` is the OLS slope of `(t, S(t))` over the exact same sample timestamps (mathematically equal to `db/dt`).
- **Why**: Eliminates ramp-lag false `SLIP/JAM` events while accurately flagging genuine object slip or jam relative to the belt.

## #7 — Low-FPS Ghost Timeout & 8-Frame Blackout Interaction (Step 0)
- **Context**: `01` §6 sets `T_ghost = 0.8 s` running time; `03` §2 tests `detector_dropout` with an 8-frame blackout at 25/10/5 FPS (`8` frames = `0.32 s` @25 FPS, `0.80 s` @10 FPS, `1.60 s` @5 FPS).
- **Decision**: Default `ghost_s = 0.85` (gives clean numerical headroom at the 10 FPS `0.80 s` boundary without inflating 25 FPS expiry), and treat `running_unseen_s <= ghost_s` as live. Report 5 FPS 8-frame blackout honestly: if an 8-frame blackout at 5 FPS (`1.6 s`) exceeds `ghost_s`, document that trade-off rather than inflating `T_ghost` so high that real lost objects never expire. Also allow 1 missed frame inside tentative confirmation (`hits >= M` with `miss_streak <= 1`) so 25% random drop does not block entry confirmation.
- **Why**: Keeps `T_ghost` physically meaningful while preventing exact-boundary rounding failures at 10 FPS.

## #8 — Detector Split (`hsv_cc` vs `yolo26n`) & CPU PyTorch Isolation (Step 0)
- **Context**: COCO-pretrained `yolo26n` cannot detect painted flat rectangles in `sim/belt_sim.py`, and installing `ultralytics` via pip defaults to large CUDA wheels unless CPU PyTorch is specified.
- **Decision**: Use `hsv_cc` as the deterministic/fast detector for synthetic sim stress scenarios and colored test objects; use `yolo26n.onnx` (exported via CPU-only `torch` + `ultralytics` inside `tools/export_onnx.py`) for COCO objects, real clips, and CPU stage/Pareto/edge benchmarks. `yolo26_onnx.py` auto-detects `(1, N, 6)` NMS-free output vs `(1, 4+C, N)` + `cv2.dnn.NMSBoxes` fallback. Keep `ultralytics` strictly outside `beltcount/`.
- **Why**: Avoids multi-GB CUDA downloads, guarantees controlled A vs B comparison, and matches `01` §5 and `02` rule 4.

## #9 — Touching-Object 1D Assumption & Reconciler Output (Step 0)
- **Context**: `01` §7 splits blobs where `len_X > 1.5 * L_med(cls)` and reconciles ledger vs flux runs.
- **Decision**: Assume single-lane / travel-axis touching (`len_X`); initialize `L_nominal` from config or median of first 5 non-split detections (clamped against >2x spikes). Reconciler tracks `ledger_count`, `flux_count`, `reconciled_count`, and `count_conf`, preferring flux when a single unsplit blob run yields `n_run > n_ledger` and preferring ledger when brief flicker splits a run.
- **Why**: Keeps 1D flux physics exact while preserving transparent auditability in `RECONCILE` events and `summary.json`.

## #10 — Controlled Eval Detection Caching (Step 0)
- **Context**: `03` runs 8 scenarios × 3 FPS × {A, B, B1, B2, B3} (24 videos, 38,400 frames × multiple passes). Running neural detection repeatedly would risk exceeding the 20 min CPU budget.
- **Decision**: Run detection once per `(video, imgsz)` in `eval/run_eval.py` and pass identical cached `Det` sequences to A, B, and ablations B1–B3, while benchmarking raw detector latency separately in `tools/bench_stages.py` and `pareto.png`.
- **Why**: Enforces "same detector, same videos, same GT" with zero variance and guarantees < 20 min eval runtime.

## #11 — Unsmoothed `v_raw` for State-Machine Hysteresis Triggers (Phase 2)
- **Context**: `median-of-5` + `EMA(0.4)` on `v_belt` adds ~0.30 s exponential decay lag on sudden stops; combined with `stopped_enter_s = 0.4 s`, total stop detection latency measured `0.68–0.74 s` (> `0.5 s` target).
- **Decision**: Feed `v_raw` into `BeltStateMachine` Schmitt hysteresis triggers (`STOPPED`/`REVERSED` enter/exit) while keeping `median-5 -> EMA(0.4)` `v_belt` for velocity telemetry, `v_nom`, and steady-state MAPE.
- **Why**: The 0.4 s Schmitt timer is already a temporal noise filter; removing double-filtering drops stop-detection latency under 0.5 s and avoids odometer lag on restart.

## #12 — Tuned ByteTrack Baseline (`A-tuned`) & Shared Homography (Step A1)
- **Context**: Ultralytics ByteTrack defaults yielded 0 tracks (100% count error) at 5 FPS (`match_thresh = 0.80` rejects ~43 px frame jumps, `IoU ~ 0.14`) and reported undefined `0.00%` object MAPE without crossings.
- **Decision**: Route `A-default` and `A-tuned` through the same `calib.pixel_to_belt()` homography as `B`; tune `track_buffer, match_thresh, track_high_thresh` once on disjoint 5 FPS seeds (`201, 202` for `regular` and `uneven`, freezing `configs/baseline_tuned.yaml`); format undefined object speed MAPE as `N/A`.
- **Why**: Isolates algorithmic method differences from calibration or default low-FPS matcher cutoffs.

## #13 — Detector Provenance Audit on Synthetic Sim vs Real Clips (Step A2)
- **Context**: COCO-pretrained `yolo26n` cannot detect flat synthetic colored squares, yet combining HSV detections with YOLO latency could misrepresent sim Pareto curves as YOLO accuracy.
- **Decision**: Record `det_backend_used_for_detections` on every row of `results/metrics.csv` and `results/pareto_data.csv`; retitle sim Pareto explicitly as `"accuracy: HSV detections (sim); latency: measured per backend"` and omit YOLO accuracy curves until genuine real-clip YOLO eval runs (Part B).
- **Why**: Enforces strict claim-to-evidence alignment.

## #14 — Low-FPS Odometer Guidance, Reconciler Window & Ghost Horizon (Step A3)
- **Context**: `tools/diagnose_counts.py` showed two linked 5 FPS failure modes: (1) unguided LK (`winSize=(21, 21)`) lost 75–88% of belt corners on ~43 px 5 FPS jumps and drifted backwards on repeating belt texture (`touching@5` lost `3.9 m` odometer travel), spawning duplicate entries beyond `0.55*L_nom`; (2) `T_ghost = 0.85 s` expired during 8-frame 5 FPS blackouts (`1.60 s`), while `CountReconciler` used a hardcoded `0.15 s` trailing window (`< 0.20 s` frame step) and counted clipped ROI-border objects into `L_nominal_m`.
- **Decision**: Use `F1_PHASE` shift to seed `cv2.OPTFLOW_USE_INITIAL_FLOW` LK when predicted/observed motion is large or LK survival `< 25%`, scale LK confidence by point survival ratio, adapt `eff_ghost_s = max(ghost_s, 10*det_dt)` paired with `_counted_cache` dedupe (`4.0 s`) and adaptive `confirm_m`, restrict `_length_samples` to interior non-split boxes, apply midpoint flux trapezoidal correction, widen `CountReconciler`'s window to `max(0.18, 1.3*dt)` extending through `t_curr` with `strict_excess` guard, add `split_idx` for relabel-free `ID_sw`, and add the `phantom` scenario (`2%` random spurious boxes).
- **Why**: Eliminates odometer aliasing and reconciler step-boundary double counts at 5 FPS while preserving `0` false counts on `phantom` and zero regression at 10/25 FPS.
