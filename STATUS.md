# Project Status (`STATUS.md`)

Updated: 2026-12-09 17:30 IST

## Phase Tracker
| Phase | Tag | Commit | State |
|---|---|---|---|
| Step 0 — Understand & Docs | — | `f5ed1b6` | DONE |
| Phase 0 — Scaffold | `phase-0` | `01a83e0` | DONE |
| Phase 1 — Simulator | `phase-1` | `7eb2451` | DONE |
| Phase 2 — Calib & Belt Motion | `phase-2` | `98c0bcd` | DONE |
| Phase 3 — Detectors | `phase-3` | (Phase 3 commit) | DONE |
| Phase 4 — Ledger & Speed | `phase-4` | — | PENDING |
| Phase 5 — Pipeline & HUD | `phase-5` | — | PENDING |
| Phase 6 — Touching, Flux & Reconcile | `phase-6` | — | PENDING |
| Phase 7 — Eval Suite | `phase-7` | — | PENDING |
| Phase 8 — Analytics & Expected | `phase-8` | — | PENDING |
| Phase 9 — Edge Optimization | `phase-9` | — | PENDING |
| Phase 10 — Polish & Submission | `phase-10` | — | PENDING |

## Git / Remote Log
- `PUSH_BLOCKED`: No GitHub remote `origin` URL provided yet and `gh auth status` reports not logged in. Committing locally on `main` and retrying push once `origin` and credentials exist (`DECISIONS #2`).

## Latest Update — 2026-12-09 (Phase 3)
- **Done**: Implemented `Det` + `Detector` protocol (`beltcount/detectors/base.py`), `HsvCcDetector` (`hsv_cc.py`), `Yolo26OnnxDetector` (`yolo26_onnx.py` supporting NMS-free `[1,1000,6]` and raw fallback), `tools/export_onnx.py` (CPU PyTorch + `ultralytics 8.4.231`), and `tools/bench_stages.py`. Exported local `weights/yolo26n.onnx` (9.5 MB, gitignored).
- **Measured**: `tools/bench_stages.py` on i5-1335U CPU (`720p`): `detect_yolo26n_640` median `46.96 ms` (p95 `49.58 ms`), `detect_hsv_cc` median `5.70 ms`, `belt_motion` median `22.56 ms` (incl. gradient), `preprocess_grad` `12.01 ms`. `yolo26_onnx` matched all 5 COCO boxes on `bus.jpg`. Full `pytest -q`: `15 passed`.
- **Not done**: Phases 4–10; real clips (`samples/real/`); remote push (`PUSH_BLOCKED`).
- **Next**: Phase 4 — `beltcount/ledger.py` (belt-frame association, prediction-driven counting, per-object speed regression, slip events) + Phase 4 sim acceptance (`regular`, `uneven`, `stop_start`, `detector_dropout`).

### History
- **2026-12-09 (Phase 2)**: Calib, belt motion, hysteresis FSM (`e89247e`, `4d1e9bb`, `98c0bcd`, tag `phase-2`, `13 passed`; ramp MAPE `2.167%`, stop_start MAPE `0.611%`, stop latency `[0.396, 0.402, 0.417] s`).
- **2026-12-09 (Phase 1)**: Completed 8 sim scenarios (`7eb2451`, tag `phase-1`, `7 passed`, `stop_start` 72 GT crossings).
- **2026-12-09 (Phase 0)**: Scaffolded package, config loader, `events.py`, `beltcount/run.py`, `.venv` Python 3.11.18 (`01a83e0`, tag `phase-0`, `4 passed`).
- **2026-12-09 (Step 0)**: Doc pack (`docs/pack/`), `UNDERSTANDING.md`, `DECISIONS.md`, `ENV.md`, `.gitignore`, `STATUS.md` committed (`f5ed1b6`).
