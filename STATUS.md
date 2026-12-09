# Project Status (`STATUS.md`)

Updated: 2026-12-09 18:28 IST

## Phase Tracker
| Phase | Tag | Commit | State |
|---|---|---|---|
| Step 0 — Understand & Docs | — | `f5ed1b6` | DONE |
| Phase 0 — Scaffold | `phase-0` | `01a83e0` | DONE |
| Phase 1 — Simulator | `phase-1` | `7eb2451` | DONE |
| Phase 2 — Calib & Belt Motion | `phase-2` | `98c0bcd` | DONE |
| Phase 3 — Detectors | `phase-3` | `c6e435f` | DONE |
| Phase 4 — Ledger & Speed | `phase-4` | `2c8bd6e` | DONE |
| Phase 5 — Pipeline & HUD | `phase-5` | `a46527b` | DONE |
| Phase 6 — Touching, Flux & Reconcile | `phase-6` | `c61a12a` | DONE |
| Phase 7 — Eval Suite | `phase-7` | (Phase 7 commit) | DONE |
| Phase 8 — Analytics & Expected | `phase-8` | — | PENDING |
| Phase 6 — Touching, Flux & Reconcile | `phase-6` | — | PENDING |
| Phase 7 — Eval Suite | `phase-7` | — | PENDING |
| Phase 8 — Analytics & Expected | `phase-8` | — | PENDING |
| Phase 9 — Edge Optimization | `phase-9` | — | PENDING |
| Phase 10 — Polish & Submission | `phase-10` | — | PENDING |

## Git / Remote Log
- `PUSH_BLOCKED`: No GitHub remote `origin` URL provided yet and `gh auth status` reports not logged in. Committing locally on `main` and retrying push once `origin` and credentials exist (`DECISIONS #2`).

## Latest Update — 2026-12-09 (Phase 7)
- **Done**: Completed full 120 s benchmark suite (`python -m eval.run_eval --all --workers 4`) across 8 scenarios × `{25,10,5}` FPS + `15` FPS curve + ablations B1–B3 + stride Pareto `{1,2,3,5}` + stage timing (`results/metrics.md`, `results/metrics.csv`, `results/timing.md`, `results/fps_robustness.png`, `results/pareto.png`).
- **Measured** (`798.3 s` = 13.3 min on `i5-1335U`, `< 20 min`):
  - **25 FPS (8/8 scenarios)**: Ours B `0.0%` count error on all 8 (`0` errors on 676 GT objects), Belt MAPE `0.45%–1.30%`, Obj MAPE `1.21%–2.66%`; Baseline A had `31.6%` error on `touching`.
  - **10 FPS**: Ours B `0.0%` error on 7/8 scenarios, `3.9%` (`3/77`) on `detector_dropout` (vs A `2.6%`, kept & explained).
  - **5 FPS**: Ours B mean `6.2%` error (`0%` `ramp`, `1.0%` `uneven`, `1.3%` `reverse`/`light`, `2.8%` `stop_start`, `32.5%` `detector_dropout` 1.6s blackout > 0.85s ghost) vs Baseline A `91.1%` mean error.
  - **CPU stage median (`720p`)**: `motion 14.00 ms`, `hsv_cc 4.52 ms`, `ledger 0.02 ms`, `hud 1.27 ms`, `yolo26n_640 45.63 ms` (`~16.4 FPS` stride 1), `yolo26n_480 26.85 ms` (`~23.7 FPS`).
- **Not done**: Phases 8–10; real clips (`samples/real/` not yet supplied); remote push (`PUSH_BLOCKED`).
- **Next**: Phase 8 — wire `beltcount/analytics.py` into `pipeline.py` & `hud.py` for throughput, utilisation, stops, spacing, and `--expected N` alerts.

### History
- **2026-12-09 (Phase 6)**: Touching splitter, flux counter, reconciler (`c61a12a`, tag `phase-6`, `25 passed`, `touching` 0 error).
- **2026-12-09 (Phase 5)**: Threaded capture, HUD + sparklines, full pipeline (`a46527b`, tag `phase-5`, `22 passed`, 120 s `stop_start` `72/72` @ `24.53 FPS`).
- **2026-12-09 (Phase 4)**: Belt-frame ledger + windowed OLS speed + slip (`bb8b695`, `2c8bd6e`, tag `phase-4`, `21 passed`, `stop_start` 120 s `72/72`, `3.73%` obj speed MAPE).
- **2026-12-09 (Phase 3)**: Detector backends (`hsv_cc`, `yolo26_onnx`) + export + `bench_stages` (`c6e435f`, tag `phase-3`, `15 passed`; `yolo26n_640` `46.96 ms`, `hsv_cc` `5.70 ms`).
- **2026-12-09 (Phase 2)**: Calib, belt motion, hysteresis FSM (`e89247e`, `4d1e9bb`, `98c0bcd`, tag `phase-2`, `13 passed`; ramp MAPE `2.167%`, stop_start MAPE `0.611%`, stop latency `[0.396, 0.402, 0.417] s`).
- **2026-12-09 (Phase 1)**: Completed 8 sim scenarios (`7eb2451`, tag `phase-1`, `7 passed`, `stop_start` 72 GT crossings).
- **2026-12-09 (Phase 0)**: Scaffolded package, config loader, `events.py`, `beltcount/run.py`, `.venv` Python 3.11.18 (`01a83e0`, tag `phase-0`, `4 passed`).
- **2026-12-09 (Step 0)**: Doc pack (`docs/pack/`), `UNDERSTANDING.md`, `DECISIONS.md`, `ENV.md`, `.gitignore`, `STATUS.md` committed (`f5ed1b6`).
