# Guardex AI — Task 1: Real-time Conveyor Belt Counter (Doc Pack)

Deadline: **Sun 13 Dec 2026, 11:59 PM IST** (target submit: Sat 12 Dec night). Form: Google Forms, needs Google sign-in for uploads.

## Files (read in this order)
| # | File | For | Purpose |
|---|------|-----|---------|
| 00 | `00_RESEARCH_GUARDEX.md` | Prit | What Guardex does, what "their numbers" really are, gap analysis |
| 01 | `01_ARCHITECTURE_SPEC.md` | Antigravity | Algorithms, math, data structures, edge cases |
| 02 | `02_ANTIGRAVITY_BUILD_PROMPT.md` | Antigravity | **Paste this first.** Repo layout, phases, acceptance tests |
| 03 | `03_EVAL_AND_BENCHMARKS.md` | Antigravity | Metrics, ablations, synthetic stress suite, targets |
| 04 | `04_RECORDING_PROTOCOL.md` | Prit | Physical setup, shot list, ground-truth capture |
| 05 | `05_SUBMISSION_CHECKLIST.md` | Prit | Form field mapping, own-words outlines, timeline |

## Core idea (one line)
**Belt-Frame Ledger**: integrate measured belt motion into an odometer `S(t)`; anchor every object in belt coordinates `b = X_img − S(t)`. Counting, identity, and tracking become invariant to belt speed changes, stops, low FPS, and detector dropouts. Deterministic logic = Python. Model = detection only.

## MoSCoW
| Priority | Item |
|---|---|
| **MUST** | Detector backend (YOLO26n ONNX, CPU) · homography calibration (A4 sheet) · belt-speed estimator (LK + RANSAC, gradient images) · odometer · belt-frame ledger + counting · per-object speed (rectified, windowed regression) · belt state machine (RUNNING/SLOW/STOPPED/REVERSED) · HUD video · JSONL event log · README · measured FPS/latency · real demo video with ground truth |
| **SHOULD** | Flux counter (2nd independent counter) + reconciler · touching-object splitter · synthetic simulator + stress suite · ablation vs ByteTrack baseline at 25/10/5 FPS · detector-stride Pareto curve · throughput/downtime analytics (OEE-lite) · `--expected N` shortfall alert · ONNX INT8 / OpenVINO benchmark |
| **COULD** | Phase-correlation fallback fusion · web dashboard (MJPEG + REST) · ArUco auto-calibration · multi-camera runner |
| **WON'T** | Training large models · cloud services · Task 2 (not provided yet) |

## Honest feasibility
- MUST set ≈ 1.5 days of agent work. SHOULD ≈ +1 day. Four days available: feasible, tight on tuning.
- Biggest risk is **not code**: it's the real video + ground truth (see 04). Shoot by Thu 10 Dec.
- Written answers must be **your own words** (form rule). Docs give outlines only, no finished prose.
- Task 2 text not provided. Paste it and the same pack gets generated.
