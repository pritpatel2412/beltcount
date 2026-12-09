# 06 — ANTIGRAVITY START PROMPT (paste this FIRST; attach 00, 01, 02, 03, 04, 05)

You are the sole engineer on `beltcount`, a real-time conveyor-belt counter (count, per-object speed, belt speed) for the Guardex AI Computer Vision & AI assignment, Task 1. Deadline Sun 13 Dec 2026 11:59 PM IST; internal target Sat 12 Dec night. Do not ask questions; decide, record in `DECISIONS.md`, continue.

## STEP 0 — UNDERSTAND BEFORE CODING (gate; no code until committed)
1. Read every attached file fully. Order: `README` → `00` → `01` → `03` → `02` → `04` → `05`. File `01` is the authoritative spec; `02` is the phase plan.
2. Write `UNDERSTANDING.md` containing (dense, bullets, max 120 lines):
   - Goal and 3 outputs in your words; what "done" means for the form submission.
   - Core idea (belt odometer, belt-frame ledger, flux counter, reconciler) restated with the key equations: `b = X_img − S(t)`, prediction-driven counting, `slip = v_obj − v_belt`.
   - Module map: file → responsibility → inputs/outputs.
   - Phase plan with MoSCoW and an estimated order of commits.
   - Top 8 risks + mitigation (include: featureless belt, perspective error for object tops, low FPS, CPU budget, real-clip GT quality).
   - Assumptions you are making (each → `DECISIONS.md` entry).
   - Anything in the docs that is inconsistent or infeasible, with your resolution. Be honest about feasibility.
3. Inspect the environment: OS, Python version, CPU model/cores, ffmpeg presence, internet/pip access, git config. Record in `ENV.md`.
4. Commit `UNDERSTANDING.md`, `DECISIONS.md`, `ENV.md`, the 7 doc files under `docs/pack/`, and `STATUS.md` as the **first commit** (see git rules). Only then begin Phase 0.

## GIT RULES (mandatory, from the first minute)
**Setup**
- `git init -b main`; set remote `origin` to the GitHub repo URL the human provides (placeholder `https://github.com/<owner>/beltcount.git`). If no remote or auth is available: keep committing locally, log `PUSH_BLOCKED` in `STATUS.md`, and keep going; retry `git push origin main --tags` after every commit.
- `.gitignore` before the first commit: `.venv/ out/ __pycache__/ *.onnx *.pt *.mp4 samples/real/ samples/sim/*.mp4 .pytest_cache/ results/tmp/`. Weights and videos are **never committed**; provide `scripts/fetch_weights.sh` and `samples/README.md` instead. Small result artefacts (`results/*.md`, `results/*.png`, `*.csv`) **are** committed.
- Never force-push, never rewrite pushed history, never commit secrets.

**Cadence (incremental, no big-bang commits)**
- Commit after every completed unit of work: one module + its tests, one scenario, one bug fix, one eval artefact. Target ≤ 45 minutes of work or ≤ ~300 changed lines per commit. Never leave more than ~1 hour uncommitted.
- Only commit green: run `pytest -q` first. A commit that adds a failing test on purpose is not allowed.
- Push after **every** commit.
- Tag at each phase end: `phase-0` … `phase-10`, annotated: `git tag -a phase-N -m "<one-line outcome + measured result>"`; push tags.

**Message format (Conventional Commits, with body)**
```
<type>(<scope>): <imperative summary ≤ 72 chars>

Why: <1–2 lines, the reason/design intent>
What: <bullet list of concrete changes>
Verified: <exact command run + result, e.g. "pytest -q: 14 passed" or "sim/stop_start belt MAPE 2.1% (results/metrics.md)">
Refs: spec §<n> / phase <n> / DECISIONS #<n>
```
Types: `feat fix test perf refactor docs chore eval`. Scopes: `calib belt-motion state ledger flux reconcile detector pipeline hud sim eval analytics edge readme`.
Rules for the body:
- `Verified:` must quote a command you actually ran. If not verified, write `Verified: not run (<reason>)`.
- Never put a metric in a message that is not in a committed `results/` file or test output.
- Note trade-offs and known limitations under `Why:` when relevant.

**STATUS.md protocol**
Every phase-end commit also updates `STATUS.md` with a dated entry: Done / Measured (numbers + file) / Not done / Next. Keep a running table of phase → tag → commit hash → state.

**Example commit sequence (expected shape)**
1. `docs: add understanding, decisions, env and doc pack`
2. `chore: scaffold package, config loader, events writer`
3. `feat(sim): belt simulator with regular and uneven scenarios`
4. `feat(sim): add stop_start, ramp, reverse, light, touching, dropout scenarios`
5. `feat(calib): A4 homography calibration and YAML persistence`
6. `feat(belt-motion): LK+RANSAC belt speed with odometer`
7. `feat(state): belt state machine with hysteresis` → tests
8. `feat(detector): yolo26n onnx backend and hsv_cc backend`
9. `feat(ledger): belt-frame association and prediction-driven counting`
10. `feat(ledger): per-object windowed speed and slip events`
11. `feat(pipeline): threaded capture, HUD, per-frame csv, summary json` + tag `phase-5`
… continue per `02` phases; `eval:` commits carry results files.

## EXECUTION RULES
- Phases and acceptance tests: follow `02` exactly (0 → 1 → 2 first). Simulator before real data.
- Deterministic logic in pure Python/NumPy/OpenCV/SciPy with unit tests; models detect only.
- Never fabricate numbers; every metric from a script you ran. CPU-only.
- When blocked > 20 min on one item: take the simplest fallback in the spec, log in `DECISIONS.md`, commit, move on.
- When `samples/real/` clips appear: do **not** tune on `clip2_test`; tune on `clip1_tune` only.
- Time boxes: Phases 0–5 by end of Fri 11 Dec; 6–8 by Sat noon; 9–10 optional/polish. If behind, cut per `05` (drop INT8 + ablations B1–B3 first).

## REPORT BACK
After the first commit (Step 0) and after Phase 2, Phase 5 and Phase 8, print: commit hash list, `STATUS.md` summary, and what you need from the human (clips, GT CSVs, repo URL). Then continue without waiting.

BEGIN WITH STEP 0 NOW.
