# 03 — Evaluation & Benchmarks

Purpose: produce **measured** evidence for every claim. Targets are goals, not promises; report actuals even if they miss.

## 1. Metrics
| Metric | Definition |
|---|---|
| Count error | `|N_pred − N_gt|`, and `% = err/N_gt` |
| Count P/R (timed) | Match predicted count events to GT crossing times within ±0.5 s; precision, recall |
| Belt speed MAPE | Mean abs % error of `v_belt` vs GT over steady-state frames (exclude ±0.5 s around transitions) |
| Stop detect latency | `t_detected − t_true` for each stop/start (s) |
| Object speed MAPE | Per-object `v_obj` at crossing vs GT |
| ID switches | Count of identity changes on GT objects (sim) |
| FPS / latency | End-to-end FPS; median + p95 ms per stage (capture, motion, detect, ledger, HUD) |
| Count confidence calibration | Fraction of `high`-conf windows with zero error |

## 2. Simulator scenarios (`sim/scenarios.yaml`)
| Name | Stress |
|---|---|
| `regular` | constant speed, even spacing (sanity) |
| `uneven` | random gaps incl. very small |
| `touching` | 30% of objects touching in pairs/triples |
| `ramp` | speed 100% → 30% → 100% |
| `stop_start` | 10 stops, 0.5–4 s each, objects under line |
| `reverse` | 2 s reverse mid-run |
| `light` | brightness ramp ±60 levels + flicker |
| `detector_dropout` | randomly drop 25% of detections + 8-frame blackout at line |
Each rendered at **25, 10, 5 FPS**, perspective warp 25–40°, noise σ=3, H.264 CRF 28, 120 s, ≥ 60 objects.

## 3. Compared systems
- **A baseline**: Ultralytics detector + ByteTrack + pixel-space line crossing; belt speed = median track pixel velocity × calibration scale; object speed from track pixel displacement.
- **B ours (full)**: Belt-Frame Ledger + flux counter + reconciler.
- **B-ablations**: (B1) no flux/reconciler, (B2) no prediction-driven counting (count on detection only), (B3) association in pixel space.
Same detector, same videos, same GT.

## 4. Experiments (what `eval.run_eval` must output)
1. **Scenario × FPS table** (A vs B): count error, belt MAPE, object MAPE, ID switches. → `results/metrics.md`.
2. **FPS-robustness plot**: count error vs input FPS {25,15,10,5} for A, B. → `results/fps_robustness.png`.
3. **Compute Pareto**: count error vs `det_stride ∈ {1,2,3,5}` and ms/frame. → `results/pareto.png`.
4. **Ablation table**: B1/B2/B3 on `touching`, `detector_dropout`, `stop_start`.
5. **Stage timing**: median/p95 ms per stage, CPU model string, thread count. → `results/timing.md`.
6. **Real clip report**: run on Prit's video; compare to manual GT (see 04): count, belt speed (treadmill display / stopwatch), 3–5 object speeds from marked-distance timing. → `results/real_clip.md`.
7. **Edge bench** (SHOULD): FP32 vs INT8/OpenVINO latency; count error delta on sim + real clip. → `results/edge_bench.md`.

## 5. Targets (goals; report actuals)
| Item | Goal |
|---|---|
| Count error, sim all scenarios @25/10 FPS (B) | ≤ 1 % (ideally 0) |
| Count error @5 FPS (B) | ≤ 2 %; baseline A visibly worse |
| Belt speed MAPE steady-state | ≤ 3 % |
| Stop detection latency | ≤ 0.5 s |
| Object speed MAPE | ≤ 5 % |
| End-to-end FPS, CPU, 720p, stride 1 | ≥ 15 |
| Config onboarding time (new camera) | ≤ 10 min |
| Real clip count error | ≤ 1 object / 50 |

## 6. Rules
- Fixed random seeds; log commit hash, CPU, versions in every results file.
- Report failures. A table row where B loses to A is kept and explained.
- Never tune on the same real clip you report as final: record **two** real clips (tune / test), see 04.
- Plots: matplotlib, titles + units, saved PNG 150 dpi.
