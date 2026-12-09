# Project Status (`STATUS.md`)

Updated: 2026-12-09 17:42 IST

## Phase Tracker
| Phase | Tag | Commit | State |
|---|---|---|---|
| Step 0 — Understand & Docs | — | `f5ed1b6` | DONE |
| Phase 0 — Scaffold | `phase-0` | `01a83e0` | DONE |
| Phase 1 — Simulator | `phase-1` | `7eb2451` | DONE |
| Phase 2 — Calib & Belt Motion | `phase-2` | `98c0bcd` | DONE |
| Phase 3 — Detectors | `phase-3` | `c6e435f` | DONE |
| Phase 4 — Ledger & Speed | `phase-4` | (Phase 4 commit) | DONE |
| Phase 5 — Pipeline & HUD | `phase-5` | — | PENDING |
| Phase 6 — Touching, Flux & Reconcile | `phase-6` | — | PENDING |
| Phase 7 — Eval Suite | `phase-7` | — | PENDING |
| Phase 8 — Analytics & Expected | `phase-8` | — | PENDING |
| Phase 9 — Edge Optimization | `phase-9` | — | PENDING |
| Phase 10 — Polish & Submission | `phase-10` | — | PENDING |

## Git / Remote Log
- `PUSH_BLOCKED`: No GitHub remote `origin` URL provided yet and `gh auth status` reports not logged in. Committing locally on `main` and retrying push once `origin` and credentials exist (`DECISIONS #2`).

## Latest Update — 2026-12-09 (Phase 4)
- **Done**: Completed `beltcount/ledger.py` (belt-frame `b = X_img - S(t)` Hungarian matching, confirmation, ghost pause on `STOPPED`, prediction-driven forward/reverse counting, windowed OLS `v_obj` regression, and `SLIP` episode detection per `DECISIONS #6,#7`).
- **Measured**: `pytest -q` green (`21 passed`); zero count error across all 6 sim checks (`regular`, `uneven`, `stop_start`, `detector_dropout`, `reverse`, `light`). Full 120 s `stop_start_25fps.mp4`: `pred=72 / gt=72 (err=0)`, `10/10` stops detected, `obj_v_mape=3.73%`.
- **Not done**: Phases 5–10; real clips (`samples/real/`); remote push (`PUSH_BLOCKED`).
- **Next**: Phase 5 — threaded capture (`capture.py`), HUD renderer (`hud.py`), and end-to-end `pipeline.py` producing `annotated.mp4`, `events.jsonl`, `per_frame.csv`, and `summary.json`.

### History
- **2026-12-09 (Phase 3)**: Detector backends (`hsv_cc`, `yolo26_onnx`) + export + `bench_stages` (`c6e435f`, tag `phase-3`, `15 passed`; `yolo26n_640` `46.96 ms`, `hsv_cc` `5.70 ms`).
- **2026-12-09 (Phase 2)**: Calib, belt motion, hysteresis FSM (`e89247e`, `4d1e9bb`, `98c0bcd`, tag `phase-2`, `13 passed`; ramp MAPE `2.167%`, stop_start MAPE `0.611%`, stop latency `[0.396, 0.402, 0.417] s`).
- **2026-12-09 (Phase 1)**: Completed 8 sim scenarios (`7eb2451`, tag `phase-1`, `7 passed`, `stop_start` 72 GT crossings).
- **2026-12-09 (Phase 0)**: Scaffolded package, config loader, `events.py`, `beltcount/run.py`, `.venv` Python 3.11.18 (`01a83e0`, tag `phase-0`, `4 passed`).
- **2026-12-09 (Step 0)**: Doc pack (`docs/pack/`), `UNDERSTANDING.md`, `DECISIONS.md`, `ENV.md`, `.gitignore`, `STATUS.md` committed (`f5ed1b6`).
