# Project Status (`STATUS.md`)

Updated: 2026-12-09 18:55 IST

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
| Phase 7 — Eval Suite | `phase-7` | `6125f84` | DONE |
| Phase 8 — Analytics & Expected | `phase-8` | `101be76` | DONE |
| Phase 9 — Edge Optimization | `phase-9` | `4187b57` | DONE |
| Phase 10 — Polish & Submission | `phase-10` | (Phase 10 commit) | DONE |
| Phase 6 — Touching, Flux & Reconcile | `phase-6` | — | PENDING |
| Phase 7 — Eval Suite | `phase-7` | — | PENDING |
| Phase 8 — Analytics & Expected | `phase-8` | — | PENDING |
| Phase 9 — Edge Optimization | `phase-9` | — | PENDING |
| Phase 10 — Polish & Submission | `phase-10` | — | PENDING |

## Git / Remote Log
- `PUSH_BLOCKED`: No GitHub remote `origin` URL provided yet and `gh auth status` reports not logged in. Committing locally on `main` and retrying push once `origin` and credentials exist (`DECISIONS #2`).

## Latest Update — 2026-12-09 (Phase 10)
- **Done**: Completed root technical `README.md`, `docs/architecture.md` (Mermaid diagram), `scripts/make_cctv_clip.sh`, `LICENSE` (MIT), `samples/out/` showcase (`hud_preview.png`, `summary.json`, `events.jsonl`), and clean `git archive` zip size verification (`< 100 MB`).
- **Measured**: Showcase 120 s `stop_start_25fps.mp4` full pipeline: `72/72` count (`high`), `shortfall=0`, `83.83%` belt utilisation, `36.01 opm`, `10` stops (`19.4 s` downtime), `32.27 FPS` end-to-end; full `pytest -q`: `28 passed`.
- **Not done**: Real-clip run (`results/real_clip.md` awaiting `samples/real/clip1_tune.mp4`, `clip2_test.mp4` + GT CSVs from human); remote push (`PUSH_BLOCKED` awaiting GitHub repo URL/auth).
- **Next**: Receive `samples/real/` clips + GT CSVs + GitHub repo URL from human; push `main --tags`; calibrate on `clip1_tune.mp4` and generate final demo output on `clip2_test.mp4`.

### History
- **2026-12-09 (Phase 9)**: Static QDQ INT8 quantization & benchmark (`4187b57`, tag `phase-9`, `28 passed`; `3.02 MB / 2.95 MB`, `0` held-out det delta).
- **2026-12-09 (Phase 8)**: `BeltAnalytics` OEE + `--expected` alerts (`101be76`, tag `phase-8`, `28 passed`).
- **2026-12-09 (Phase 7)**: Full 120 s eval suite (`6125f84`, tag `phase-7`, `798.3 s` runtime; `0.0%` B count error 8/8 @ 25 FPS, `6.2%` vs `91.1%` A @ 5 FPS).
- **2026-12-09 (Phase 6)**: Touching splitter, flux counter, reconciler (`c61a12a`, tag `phase-6`, `25 passed`, `touching` 0 error).
- **2026-12-09 (Phase 5)**: Threaded capture, HUD + sparklines, full pipeline (`a46527b`, tag `phase-5`, `22 passed`, 120 s `stop_start` `72/72` @ `24.53 FPS`).
- **2026-12-09 (Phase 4)**: Belt-frame ledger + windowed OLS speed + slip (`bb8b695`, `2c8bd6e`, tag `phase-4`, `21 passed`, `stop_start` 120 s `72/72`, `3.73%` obj speed MAPE).
- **2026-12-09 (Phase 3)**: Detector backends (`hsv_cc`, `yolo26_onnx`) + export + `bench_stages` (`c6e435f`, tag `phase-3`, `15 passed`; `yolo26n_640` `46.96 ms`, `hsv_cc` `5.70 ms`).
- **2026-12-09 (Phase 2)**: Calib, belt motion, hysteresis FSM (`e89247e`, `4d1e9bb`, `98c0bcd`, tag `phase-2`, `13 passed`; ramp MAPE `2.167%`, stop_start MAPE `0.611%`, stop latency `[0.396, 0.402, 0.417] s`).
- **2026-12-09 (Phase 1)**: Completed 8 sim scenarios (`7eb2451`, tag `phase-1`, `7 passed`, `stop_start` 72 GT crossings).
- **2026-12-09 (Phase 0)**: Scaffolded package, config loader, `events.py`, `beltcount/run.py`, `.venv` Python 3.11.18 (`01a83e0`, tag `phase-0`, `4 passed`).
- **2026-12-09 (Step 0)**: Doc pack (`docs/pack/`), `UNDERSTANDING.md`, `DECISIONS.md`, `ENV.md`, `.gitignore`, `STATUS.md` committed (`f5ed1b6`).
