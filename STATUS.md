# Project Status (`STATUS.md`)

Updated: 2026-12-09 17:00 IST

## Phase Tracker
| Phase | Tag | Commit | State |
|---|---|---|---|
| Step 0 — Understand & Docs | — | `f5ed1b6` | DONE |
| Phase 0 — Scaffold | `phase-0` | (Phase 0 commit) | DONE |
| Phase 1 — Simulator | `phase-1` | — | PENDING |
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

## Latest Update — 2026-12-09 (Phase 0)
- **Done**: Set up Python `3.11.18` `.venv` via `uv`; added `pyproject.toml`, `requirements.txt`, `configs/{default,demo_cam}.yaml`, `beltcount/{__init__,config,events,run}.py`, `scripts/fetch_weights.sh`, `samples/README.md`, and `tests/test_phase0.py`.
- **Measured**: `.venv\Scripts\python.exe -m pytest -q`: `4 passed in 1.05s`; `python -m beltcount.run --help` exited `0`.
- **Not done**: Phases 1–10; real clips (`samples/real/`); remote push (`PUSH_BLOCKED`).
- **Next**: Phase 1 — build `sim/belt_sim.py` and `sim/scenarios.yaml` with all 8 stress scenarios and `gt.json`.

### History
- **2026-12-09 (Step 0)**: Doc pack (`docs/pack/`), `UNDERSTANDING.md`, `DECISIONS.md`, `ENV.md`, `.gitignore`, `STATUS.md` committed (`f5ed1b6`).
