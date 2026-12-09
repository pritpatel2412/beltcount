# Project Status (`STATUS.md`)

Updated: 2026-12-09 17:48 IST

## Phase Tracker
| Phase | Tag | Commit | State |
|---|---|---|---|
| Step 0 — Understand & Docs | — | `f5ed1b6` | DONE |
| Phase 0 — Scaffold | `phase-0` | `01a83e0` | DONE |
| Phase 1 — Simulator | `phase-1` | `7eb2451` | DONE |
| Phase 2 — Calib & Belt Motion | `phase-2` | `98c0bcd` | DONE |
| Phase 3 — Detectors | `phase-3` | `c6e435f` | DONE |
| Phase 4 — Ledger & Speed | `phase-4` | `2c8bd6e` | DONE |
| Phase 5 — Pipeline & HUD | `phase-5` | (Phase 5 commit) | DONE |
| Phase 6 — Touching, Flux & Reconcile | `phase-6` | — | PENDING |
| Phase 6 — Touching, Flux & Reconcile | `phase-6` | — | PENDING |
| Phase 7 — Eval Suite | `phase-7` | — | PENDING |
| Phase 8 — Analytics & Expected | `phase-8` | — | PENDING |
| Phase 9 — Edge Optimization | `phase-9` | — | PENDING |
| Phase 10 — Polish & Submission | `phase-10` | — | PENDING |

## Git / Remote Log
- `PUSH_BLOCKED`: No GitHub remote `origin` URL provided yet and `gh auth status` reports not logged in. Committing locally on `main` and retrying push once `origin` and credentials exist (`DECISIONS #2`).

## Latest Update — 2026-12-09 (Phase 5)
- **Done**: Implemented `beltcount/capture.py` (threaded lossless file prefetch / drop-oldest live RTSP, real timestamps, `--fps-cap`), `beltcount/hud.py` (spec §9 HUD + slip colors + 30 s sparklines), `beltcount/pipeline.py` (annotated MP4, `events.jsonl`, `per_frame.csv`, `summary.json`), and `tools/annotate_counts.py`. Verified HUD layout visually on `hud_sample.png`.
- **Measured**: `pytest -q` green; CLI `beltcount.run` on 120 s `stop_start_25fps.mp4` (`--expected 72 --headless`): `final_count=72` (`shortfall=0`), `v_belt_mean_running=0.356 m/s`, `10/10` stops logged, `end_to_end_fps=24.53` (median stage ms before HUD ROI optimization: motion `21.63`, detect `5.49`, ledger `0.29`, hud `13.63`, total `40.76`).
- **Not done**: Phases 6–10; real clips (`samples/real/clip1_tune.mp4`, `clip2_test.mp4` not yet supplied); remote push (`PUSH_BLOCKED`).
- **Next**: Phase 6 — touching-object splitter, independent `flux.py`, and `reconcile.py` (`count_conf`).

### History
- **2026-12-09 (Phase 4)**: Belt-frame ledger + windowed OLS speed + slip (`bb8b695`, `2c8bd6e`, tag `phase-4`, `21 passed`, `stop_start` 120 s `72/72`, `3.73%` obj speed MAPE).
- **2026-12-09 (Phase 3)**: Detector backends (`hsv_cc`, `yolo26_onnx`) + export + `bench_stages` (`c6e435f`, tag `phase-3`, `15 passed`; `yolo26n_640` `46.96 ms`, `hsv_cc` `5.70 ms`).
- **2026-12-09 (Phase 2)**: Calib, belt motion, hysteresis FSM (`e89247e`, `4d1e9bb`, `98c0bcd`, tag `phase-2`, `13 passed`; ramp MAPE `2.167%`, stop_start MAPE `0.611%`, stop latency `[0.396, 0.402, 0.417] s`).
- **2026-12-09 (Phase 1)**: Completed 8 sim scenarios (`7eb2451`, tag `phase-1`, `7 passed`, `stop_start` 72 GT crossings).
- **2026-12-09 (Phase 0)**: Scaffolded package, config loader, `events.py`, `beltcount/run.py`, `.venv` Python 3.11.18 (`01a83e0`, tag `phase-0`, `4 passed`).
- **2026-12-09 (Step 0)**: Doc pack (`docs/pack/`), `UNDERSTANDING.md`, `DECISIONS.md`, `ENV.md`, `.gitignore`, `STATUS.md` committed (`f5ed1b6`).
