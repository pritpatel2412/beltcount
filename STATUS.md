# Project Status (`STATUS.md`)

Updated: 2026-12-09 17:20 IST

## Phase Tracker
| Phase | Tag | Commit | State |
|---|---|---|---|
| Step 0 — Understand & Docs | — | `f5ed1b6` | DONE |
| Phase 0 — Scaffold | `phase-0` | `01a83e0` | DONE |
| Phase 1 — Simulator | `phase-1` | `7eb2451` | DONE |
| Phase 2 — Calib & Belt Motion | `phase-2` | `e89247e`..`phase-2` | DONE |
| Phase 3 — Detectors | `phase-3` | — | PENDING |
| Phase 4 — Ledger & Speed | `phase-4` | — | PENDING |
| Phase 5 — Pipeline & HUD | `phase-5` | — | PENDING |
| Phase 6 — Touching, Flux & Reconcile | `phase-6` | — | PENDING |
| Phase 7 — Eval Suite | `phase-7` | — | PENDING |
| Phase 8 — Analytics & Expected | `phase-8` | — | PENDING |
| Phase 9 — Edge Optimization | `phase-9` | — | PENDING |
| Phase 10 — Polish & Submission | `phase-10` | — | PENDING |

## Git / Remote Log
- `PUSH_BLOCKED`: No GitHub remote `origin` URL provided yet and `gh auth status` reports not logged in. Committing locally on `main` and retrying push once `origin` and credentials exist (`DECISIONS #2`).

## Latest Update — 2026-12-09 (Phase 2)
- **Done**: Implemented A4 homography & axis-aligned calibration (`beltcount/calib.py`, `tools/calibrate.py`), Sobel-gradient LK+RANSAC belt odometer + F1–F3 fallbacks + luma monitor (`beltcount/belt_motion.py`), and Schmitt-hysteresis state machine (`beltcount/belt_state.py`, `DECISIONS #11`).
- **Measured**: `pytest -q` all green (`13 passed`); sim `ramp` steady-state belt speed MAPE = `2.167%` (`<= 3%`), `stop_start` MAPE = `0.611%` (`<= 3%`), stop detection latencies = `[0.396, 0.402, 0.417] s` (`<= 0.50 s`, `tests/test_state.py`).
- **Not done**: Phases 3–10; real clips (`samples/real/`); remote push (`PUSH_BLOCKED`).
- **Next**: Phase 3 — detector backends (`beltcount/detectors/{base,hsv_cc,yolo26_onnx}.py`), `tools/export_onnx.py`, and `tools/bench_stages.py`.

### History
- **2026-12-09 (Phase 1)**: Completed 8 sim scenarios (`7eb2451`, tag `phase-1`, `7 passed`, `stop_start` 72 GT crossings).
- **2026-12-09 (Phase 0)**: Scaffolded package, config loader, `events.py`, `beltcount/run.py`, `.venv` Python 3.11.18 (`01a83e0`, tag `phase-0`, `4 passed`).
- **2026-12-09 (Step 0)**: Doc pack (`docs/pack/`), `UNDERSTANDING.md`, `DECISIONS.md`, `ENV.md`, `.gitignore`, `STATUS.md` committed (`f5ed1b6`).
