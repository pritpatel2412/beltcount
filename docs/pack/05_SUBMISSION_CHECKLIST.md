# 05 — Submission Checklist (Task 1)

Deadline **Sun 13 Dec 2026, 11:59 PM IST**. Target: submit **Sat 12 Dec by night**. Sign in with Google before uploading. Do a dry-run upload of a small file first.

## Timeline
| Day | You | Antigravity |
|---|---|---|
| Wed 9 Dec (today) | Read 00, 04. Gather belt/objects/camera spot. Paste 02 + attach 00, 01, 03 into Antigravity. | Phases 0–2 (scaffold, simulator, calibration, belt motion) |
| Thu 10 Dec | **Shoot clip 1 + clip 2**, GT notes, transcode (04-F). Hand over `samples/real/`. | Phases 3–5 (detector, ledger, pipeline, HUD) first end-to-end |
| Fri 11 Dec | Calibrate on real clip, tune on clip 1 only. Review HUD. | Phases 6–8 (flux, eval suite, analytics) |
| Sat 12 Dec | Final run on clip 2, record demo video, write your answers, upload. | Phases 9–10 (edge bench, README polish) |
| Sun 13 Dec | Buffer only. Don't start new work. | — |

If behind on Fri: drop Phase 9 (INT8) and ablations B1–B3; keep Phases 6 (flux) and the 25/10/5 FPS comparison.

## Form field mapping
| Form field | Deliver |
|---|---|
| GitHub repo link (optional) | Public repo, no weights > 100 MB, README with measured tables |
| Upload code (≤10 files, 100 MB each) | Zip of repo (`git archive`), plus `README.md`, `requirements.txt`, `pipeline.py`, `ledger.py`, `belt_motion.py` as separate files if the zip is rejected |
| Demo video (CCTV-like, not 4K, slightly off-angle) | Annotated HUD run of **clip 2 (test)**, 720p, 2–3 min, + raw-input inset. Show: normal, touching, slow, stop, light change |
| Other files (optional) | `results/metrics.md`, 2–3 plots, sample frames, `configs/demo_cam.yaml`, `events.jsonl`, `summary.json`, weights if small |
| Plan of action (short) | Your words; outline below |
| In your own words | **Your words only, not AI.** Outline below |

## Own-words outlines (questions to answer, not text to copy)
**Plan of action (short)** — cover, in your voice:
- What the three numbers are and how each is measured (one sentence each).
- The one idea that makes it robust (belt odometer / objects anchored to the belt).
- How you checked it (real clips, ground truth, simulator).
- What you'd do next on a real factory line.

**What was this task about, and how did you think about it?** — answer these:
- What problem does a plant manager actually have? Why isn't "YOLO + line crossing" enough on a real line?
- Which of the failure cases in the task (touching, uneven spacing, slow/stop, light) worried you most, and what did you do about it?
- What surprised you or didn't work first time?
- What are the honest limits of your result (numbers you measured, not what you hoped)?
- Why this model/speed trade-off for edge devices?
Write short, plain, first person. Keep your own phrasing even if imperfect; they said AI-written answers here are not allowed.

## Pre-submit gate (all must be true)
- [ ] Demo video plays, ≤ 720p, shows count, belt speed, per-object speed live
- [ ] Every number in README/answers appears in `results/` (no invented figures)
- [ ] Final run used **clip 2**, never tuned on
- [ ] Code runs from a clean clone with the README quickstart
- [ ] Count on video matches your manual GT, or the discrepancy is stated honestly
- [ ] Both written answers are yours
- [ ] Reply email not needed again; if a question comes up, email info@guardex.ai

## Likely reviewer questions (prepare 1–2 line answers yourself)
- Why not just count line crossings? What happens when the belt stops?
- How is absolute speed calibrated, and how accurate is it?
- What runs on an edge device, and what's the latency budget?
- How does it behave at 5 FPS?
- Where does it fail?
