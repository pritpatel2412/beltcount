# Project Status (`STATUS.md`)

Updated: 2026-12-09 17:10 IST

## Phase Tracker
| Phase | Tag | Commit | State |
|---|---|---|---|
| Step 0 — Understand & Docs | — | `f5ed1b6` | DONE |
| Phase 0 — Scaffold | `phase-0` | `01a83e0` | DONE |
| Phase 1 — Simulator | `phase-1` | `8ac9445` + phase-1 | DONE |
| Phase 2 — Calib & Belt Motion | `phase-2` | — | PENDING |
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

## Latest Update — 2026-12-09 (Phase 1)
- **Done**: Completed all 8 synthetic scenarios in `sim/scenarios.yaml` (`regular`, `uneven`, `touching`, `ramp`, `stop_start`, `reverse`, `light`, `detector_dropout`) with `>= 60` objects each; verified `stop_start` 120 s sample generation (`samples/sim/stop_start_25fps.mp4`, 3.46 MB). Added `samples/sim/*_gt.json` to `.gitignore`.
- **Measured**: `.venv\Scripts\python.exe -m pytest -q`: `7 passed in 14.53s`; `stop_start` 120 s @ 25 FPS generated `72` true crossings, `10` stops (`298` stopped frames with object near line); `reverse` verified `1` reverse crossing (`dir=-1`).
- **Not done**: Phases 2–10; real clips (`samples/real/`); remote push (`PUSH_BLOCKED`).
- **Next**: Phase 2 — `beltcount/calib.py`, `tools/calibrate.py`, `beltcount/belt_motion.py` (LK+RANSAC + F1–F3 fallbacks + luma monitor), and `beltcount/belt_state.py`.

### History
- **2026-12-09 (Phase 0)**: Scaffolded package, config loader, `events.py`, `beltcount/run.py`, `.venv` Python 3.11.18 (`01a83e0`, tag `phase-0`, `4 passed`).
- **2026-12-09 (Step 0)**: Doc pack (`docs/pack/`), `UNDERSTANDING.md`, `DECISIONS.md`, `ENV.md`, `.gitignore`, `STATUS.md` committed (`f5ed1b6`).
