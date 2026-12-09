# 02 — ANTIGRAVITY MASTER BUILD PROMPT (paste this, attach files 00, 01, 03)

## Role
You are building `beltcount`: a real-time conveyor-belt counter for the Guardex AI Computer Vision & AI assignment (Task 1). Read `01_ARCHITECTURE_SPEC.md` and `03_EVAL_AND_BENCHMARKS.md` fully before coding. Spec is authoritative. If something is ambiguous, pick the simplest option that satisfies the spec, document it in `DECISIONS.md`, and continue. Do not ask questions.

## Hard rules
1. Deterministic logic (calibration, odometry, association, counting, state machine, reconciliation, analytics) is **pure Python/NumPy/OpenCV/SciPy**, unit-tested. Models do detection only.
2. **Never fabricate numbers.** Every metric in README/results must come from a script you ran. If you cannot run something, say so in `STATUS.md`.
3. CPU-only must work. No GPU, no cloud calls, no API keys.
4. Python 3.11; deps: `numpy opencv-python scipy onnxruntime pyyaml pytest tqdm matplotlib`; `ultralytics` only for ONNX export + ByteTrack baseline (isolated in `tools/` and `baselines/`).
5. Real timestamps for `dt`. No hard-coded FPS.
6. Keep code readable: type hints, docstrings on public functions, functions < 60 lines.
7. After each phase: run tests, commit, append to `STATUS.md` (done / measured / next).

## Repo layout
```
beltcount/
  README.md  DECISIONS.md  STATUS.md  pyproject.toml  requirements.txt
  configs/default.yaml  configs/demo_cam.yaml
  beltcount/
    __init__.py  capture.py  calib.py  belt_motion.py  belt_state.py
    ledger.py  flux.py  reconcile.py  analytics.py  hud.py  events.py  pipeline.py
    detectors/{base.py,yolo26_onnx.py,hsv_cc.py}
  tools/{calibrate.py,annotate_counts.py,export_onnx.py,make_cctv_clip.sh,bench_stages.py}
  baselines/bytetrack_line.py
  sim/belt_sim.py  sim/scenarios.yaml
  eval/{metrics.py,run_eval.py,plots.py}
  tests/{test_calib.py,test_belt_motion.py,test_state.py,test_ledger.py,test_flux.py,test_pipeline_sim.py}
  samples/  results/  out/
```
CLI: `python -m beltcount.run --video X.mp4 --config configs/demo_cam.yaml [--det-stride 1] [--fps-cap N] [--expected N] [--headless] [--save out/]`.

## Phases (MoSCoW tagged). Acceptance = tests pass + stated artefact exists.

### Phase 0 — Scaffold (MUST)
pyproject, venv instructions, config loader (YAML → dataclasses), logging, `events.py` JSONL writer.
Accept: `pytest -q` runs; `python -m beltcount.run --help` works.

### Phase 1 — Simulator first (MUST, enables everything else)
`sim/belt_sim.py`: render scrolling textured belt + coloured objects; params: belt speed profile (constant, ramp, stop/start, reverse), object spacing (regular, random, **touching**), perspective warp (off-angle), noise, brightness ramps, JPEG/H.264 compression, fps (25/10/5). Emit `video.mp4` + `gt.json` (per-frame belt v, per-object id/speed, true count, crossing times).
Accept: `python -m sim.belt_sim --scenario stop_start --out samples/sim/` creates files; 8 scenarios in `scenarios.yaml` (see 03).

### Phase 2 — Calibration + belt motion (MUST)
`calib.py`, `tools/calibrate.py` (OpenCV click UI; also `--auto-sim` reading ground-truth H from sim for tests), `belt_motion.py` with LK+RANSAC, gradient images, odometer, fallbacks F1–F3, luma monitor. `belt_state.py` per spec.
Accept: on sim `ramp` and `stop_start`: belt speed MAPE ≤ 3 % steady-state; stop detected within 0.5 s of truth; tests for state hysteresis.

### Phase 3 — Detector backends (MUST)
`yolo26_onnx.py` (export via `tools/export_onnx.py`, `yolo26n`, imgsz configurable, NMS-free decode), `hsv_cc.py`. Class filter via config.
Accept: `tools/bench_stages.py` prints median ms/frame per stage on this CPU; detector runs on a sample frame and returns boxes.

### Phase 4 — Ledger + counting + object speed (MUST)
Exactly per spec §6. Prediction-driven counting, confirmation (M), ghost logic, per-object windowed regression, slip events.
Accept: sim scenarios `regular`, `uneven`, `stop_start`, `detector_dropout` → count error 0 on all; tests cover every edge-case row in spec §10 that is feasible in sim.

### Phase 5 — Pipeline + HUD + outputs (MUST)
`pipeline.py` threaded (capture thread drop-oldest; main loop), `hud.py`, per_frame.csv, summary.json, annotated.mp4. Live display optional (`--headless`).
Accept: end-to-end run on a sim clip and on `samples/real/*.mp4` produces all outputs; HUD matches spec §9.

### Phase 6 — Touching objects, flux counter, reconciler (SHOULD)
Splitter, `flux.py`, `reconcile.py`, `count_conf` badge.
Accept: sim `touching` scenario count error 0; reconciler unit tests (agree / disagree / long-blob).

### Phase 7 — Evaluation suite (SHOULD, but required for write-up)
`eval/run_eval.py` per file 03: all scenarios × fps {25,10,5} × {ours, baseline_bytetrack}; stride Pareto; stage timing; writes `results/metrics.md`, `results/*.png`, `results/*.csv`.
Accept: `make eval` (or `python -m eval.run_eval --all`) completes < 20 min on CPU; plots exist.

### Phase 8 — Analytics + `--expected` (SHOULD)
Throughput, utilisation, stop log, shortfall alert → `summary.json` and HUD.

### Phase 9 — Edge optimisation (SHOULD)
INT8 or OpenVINO export of detector; benchmark table (FP32 vs INT8 ms, mAP not required but note accuracy impact on a held-out sample of count error).
Accept: `results/edge_bench.md`.

### Phase 10 — Polish (MUST for submission)
README (see below), `docs/` architecture diagram (mermaid), run instructions < 10 commands, sample outputs in `samples/out/`, `scripts/make_cctv_clip.sh` (ffmpeg downscale to 1280x720, 10 fps, CRF 28), license, `.gitignore` (no weights > 100 MB; weights fetched by script).

## README skeleton (agent writes TECHNICAL README only; human writes the form answers)
1. What it does (3 lines) + GIF/screenshot.
2. Quickstart (install, calibrate, run).
3. Method: belt odometer, belt-frame ledger, flux counter (diagram).
4. Results: **tables pulled from `results/metrics.md`** (measured), FPS-robustness and Pareto plots.
5. Edge notes: CPU ms per stage, INT8.
6. Limitations (spec 00 caveats) and how to extend.

## Definition of done
- `pytest -q` green. `python -m eval.run_eval --all` produces tables. Real-video run produces annotated mp4 + events + summary.
- `STATUS.md` lists: what ran, measured numbers, anything not done.
- Repo can be zipped < 100 MB without weights.

## Start now
Begin with Phase 0 → 1 → 2 in order. Commit after each phase. Report `STATUS.md` after Phase 5 (first end-to-end demo).
