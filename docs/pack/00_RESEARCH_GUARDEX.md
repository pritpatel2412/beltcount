# 00 — Guardex Research & Gap Analysis

Sources: guardex.ai, ANI/Business Standard press release (18 Jun 2026), Masters' Union placement report, Guardex JD + intern listings (Oct 2026). Retrieved 9 Dec 2026.

## Who they are (verified from public pages)
- Guardex (guardex.ai): AI video intelligence for factories on **existing CCTV**; "digital supervisor". Founded May 2025; incubated at IIT Kanpur and Masters' Union, MU Ventures-backed.
- Founders: Naman Jain (operations/strategy), Aniket Goel (AI & product, defense-tech background). Hiring contact for this round: info@guardex.ai.
- Site claims: **50+ use cases**, **deployment < 1 week** (D1 use case → D2 cameras → D3–5 model trained → D6 validated → D7 live), custom model per factory, "running locally", works with Hikvision / Dahua / CP Plus / Prama / Uniview / Bosch, no new hardware.
- Use cases shown that touch this task: **"Truck Loading Count: cartons counted onto each truck against the dispatch order"**, loading & output analytics, packing-line activity heatmap, line efficiency, machine utilisation / idle detection.
- JD language: object detection, activity recognition, person re-ID, tracking; optimise for **edge + cloud**; **multi-camera, low-FPS setups**; own model lifecycle incl. **quantization**; feedback loops. Intern JD: YOLO, OpenCV, fine-tuning, inference optimisation, Docker.
- Not them (don't cite): "Guardex Technology / SafeVision" (content-moderation API on Product Hunt) and "CCTV-GPT" (different company). Relationship to Guardex unverified; ignore.

## "Beat them on their own numbers": honest read
Guardex publishes **no accuracy, FPS, or latency figures** (their accuracy widget is blank). So there is no literal number to beat. What they do publish are **operating constraints**. Beat those, with *measured* evidence:

| Their stated constraint | Our measurable answer |
|---|---|
| Existing CCTV, no new hardware | Runs on RTSP/file at 720p, H.264, 5–15 FPS, off-angle; 4-click calibration with an A4 sheet |
| Low-FPS, multi-camera | Accuracy held at **5 FPS** (belt-frame tracking is FPS-insensitive); detector stride 2–3 with exact belt-frame prediction → multi-camera headroom per core |
| Edge devices, sensible model choice | YOLO26n ONNX, CPU-only; per-stage ms table; INT8/OpenVINO variant; no GPU assumed |
| Live in < 1 week | **Config-only onboarding**: `calibrate.py` + YAML, target < 10 min per camera |
| Counting against an order (truck loading) | `--expected N` → live shortfall/overage alert + reconciliation of two independent counters |
| Productivity / line efficiency | Throughput (obj/min), belt utilisation %, stop events with durations, from the same pipeline |

## Gap analysis: typical naive solution vs ours
| Real-line problem (from task text) | Naive (YOLO + ByteTrack + line) fails because | Belt-Frame Ledger |
|---|---|---|
| Objects touching | One merged box → undercount | Length-based splitter + flux counter cross-check |
| Uneven spacing | Fine for tracker, but speed from boxes is noisy | Windowed regression in rectified metres |
| Belt slows / stops | Kalman constant-velocity predicts wrong, ID switches, double counts | Objects are static in belt frame; odometer pauses with belt; no double count |
| Changing light | Feature/box jitter, detector flicker | Gradient-image motion estimation, luminance monitor, exposure flag |
| Low FPS CCTV | Big pixel jumps break association | Association in belt frame (displacement ≈ 0 by construction) |
| Detector misses at the count line | Missed count | Count fires from prediction `b + S(t)` after confirmation, no detection needed at crossing |
| Belt speed from objects | Wrong when belt empty / objects slip | Belt speed from belt texture; object speed independent; **slip = v_obj − v_belt** flags jams |

## Differentiators to lead with in write-up/video
1. Belt odometer + belt-frame identity (the idea).
2. Two independent counters reconciled, with confidence.
3. FPS-robustness curve (25/10/5) and accuracy-vs-compute (detector stride) curve, **measured**.
4. Jam/slip detection and stop/utilisation analytics (maps to their "line efficiency").
5. Reproducible simulator with exact ground truth + stress suite.

## Caveats to state honestly in README
- Absolute speed accuracy depends on calibration quality; report measured error vs stopwatch/treadmill ground truth.
- Homography is valid for the belt plane; object positions use bbox bottom-centre (contact point).
- Synthetic results validate the deterministic logic, not the detector.
