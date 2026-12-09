# Benchmark Metrics (`results/metrics.md`)

- **Commit**: `4cccaa1` | **CPU**: `13th Gen Intel(R) Core(TM) i5-1335U` (`12` logical cores, `workers=4`) | **Python**: `3.11.18` | **Duration/clip**: `120.0 s` | **Seeds**: fixed (`101..108`) | **Eval runtime**: `1368.1 s`

## 1. Scenario × FPS: A-default vs A-tuned vs Ours B (Belt-Frame Ledger + Flux)

| Scenario | FPS | Det Backend | GT | A-def Err (%) | A-def Belt/Obj MAPE | A-tuned Err (%) | A-tuned Belt/Obj MAPE | B Count | B Err (%) | B Belt/Obj MAPE | B IDSw | Note |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| regular | 25 | hsv_cc (sim) | 77 | 0 (0.0%) | 4.21% / 3.90% | 0 (0.0%) | 4.21% / 3.90% | 77 | 0 (0.0%) | 0.68% / 1.37% | 0 |  |
| regular | 10 | hsv_cc (sim) | 77 | 0 (0.0%) | 2.56% / 1.64% | 0 (0.0%) | 2.56% / 1.64% | 77 | 0 (0.0%) | 0.17% / 1.23% | 0 |  |
| regular | 5 | hsv_cc (sim) | 77 | 77 (100.0%) | 95.64% / N/A | 1 (1.3%) | 2.07% / 1.18% | 77 | 0 (0.0%) | 0.14% / 1.24% | 0 |  |
| uneven | 25 | hsv_cc (sim) | 101 | 0 (0.0%) | 4.66% / 3.90% | 0 (0.0%) | 4.66% / 3.90% | 101 | 0 (0.0%) | 0.58% / 1.64% | 0 |  |
| uneven | 10 | hsv_cc (sim) | 101 | 0 (0.0%) | 3.09% / 1.95% | 0 (0.0%) | 3.10% / 1.95% | 101 | 0 (0.0%) | 0.22% / 1.44% | 0 |  |
| uneven | 5 | hsv_cc (sim) | 101 | 101 (100.0%) | 95.86% / N/A | 5 (5.0%) | 2.66% / 1.13% | 101 | 0 (0.0%) | 0.18% / 1.51% | 0 |  |
| touching | 25 | hsv_cc (sim) | 95 | 30 (31.6%) | 8.63% / 3.35% | 30 (31.6%) | 8.67% / 3.35% | 95 | 0 (0.0%) | 0.45% / 1.21% | 0 |  |
| touching | 10 | hsv_cc (sim) | 95 | 30 (31.6%) | 6.49% / 1.61% | 30 (31.6%) | 6.68% / 1.61% | 95 | 0 (0.0%) | 0.17% / 1.22% | 0 |  |
| touching | 5 | hsv_cc (sim) | 95 | 73 (76.8%) | 44.44% / 1.24% | 34 (35.8%) | 6.19% / 0.97% | 95 | 0 (0.0%) | 0.08% / 1.23% | 0 |  |
| ramp | 25 | hsv_cc (sim) | 63 | 0 (0.0%) | 8.21% / 4.80% | 0 (0.0%) | 8.21% / 4.80% | 63 | 0 (0.0%) | 1.30% / 1.56% | 0 |  |
| ramp | 10 | hsv_cc (sim) | 63 | 0 (0.0%) | 4.19% / 2.63% | 0 (0.0%) | 4.19% / 2.63% | 63 | 0 (0.0%) | 0.80% / 1.57% | 0 |  |
| ramp | 5 | hsv_cc (sim) | 63 | 39 (61.9%) | 41.09% / 1.44% | 0 (0.0%) | 2.97% / 1.36% | 63 | 0 (0.0%) | 1.28% / 1.39% | 0 |  |
| stop_start | 25 | hsv_cc (sim) | 72 | 0 (0.0%) | 5.83% / 3.57% | 0 (0.0%) | 5.85% / 3.57% | 72 | 0 (0.0%) | 0.71% / 2.35% | 0 |  |
| stop_start | 10 | hsv_cc (sim) | 72 | 0 (0.0%) | 2.94% / 2.90% | 0 (0.0%) | 2.94% / 2.90% | 72 | 0 (0.0%) | 0.39% / 3.85% | 0 |  |
| stop_start | 5 | hsv_cc (sim) | 72 | 65 (90.3%) | 84.80% / 48.33% | 4 (5.6%) | 3.03% / 2.81% | 72 | 0 (0.0%) | 1.79% / 5.29% | 0 |  |
| reverse | 25 | hsv_cc (sim) | 79 | 0 (0.0%) | 4.40% / 3.32% | 0 (0.0%) | 4.40% / 3.32% | 79 | 0 (0.0%) | 0.77% / 2.66% | 2 |  |
| reverse | 10 | hsv_cc (sim) | 79 | 0 (0.0%) | 2.77% / 1.64% | 0 (0.0%) | 2.78% / 1.64% | 79 | 0 (0.0%) | 0.27% / 2.29% | 2 |  |
| reverse | 5 | hsv_cc (sim) | 79 | 79 (100.0%) | 93.15% / N/A | 6 (7.6%) | 6.15% / 1.07% | 79 | 0 (0.0%) | 0.74% / 1.91% | 2 |  |
| light | 25 | hsv_cc (sim) | 77 | 0 (0.0%) | 3.94% / 3.73% | 0 (0.0%) | 3.94% / 3.73% | 77 | 0 (0.0%) | 0.56% / 1.21% | 0 |  |
| light | 10 | hsv_cc (sim) | 77 | 0 (0.0%) | 2.39% / 1.59% | 0 (0.0%) | 2.39% / 1.59% | 77 | 0 (0.0%) | 0.27% / 1.02% | 0 |  |
| light | 5 | hsv_cc (sim) | 77 | 77 (100.0%) | 96.39% / N/A | 16 (20.8%) | 6.90% / 0.97% | 77 | 0 (0.0%) | 0.13% / 1.13% | 0 |  |
| detector_dropout | 25 | hsv_cc (sim) | 77 | 0 (0.0%) | 10.85% / 3.58% | 1 (1.3%) | 10.85% / 3.62% | 77 | 0 (0.0%) | 0.84% / 1.67% | 8 |  |
| detector_dropout | 10 | hsv_cc (sim) | 77 | 2 (2.6%) | 11.22% / 1.65% | 2 (2.6%) | 10.81% / 1.65% | 77 | 0 (0.0%) | 0.28% / 1.89% | 14 |  |
| detector_dropout | 5 | hsv_cc (sim) | 77 | 77 (100.0%) | 96.24% / N/A | 61 (79.2%) | 59.56% / 1.84% | 76 | 1 (1.3%) | 0.12% / 2.07% | 7 |  |
| phantom | 25 | hsv_cc (sim) | 77 | 0 (0.0%) | 4.35% / 4.31% | 0 (0.0%) | 4.35% / 4.31% | 77 | 0 (0.0%) | 0.57% / 1.54% | 0 |  |
| phantom | 10 | hsv_cc (sim) | 77 | 0 (0.0%) | 2.73% / 1.93% | 0 (0.0%) | 2.73% / 1.93% | 77 | 0 (0.0%) | 0.25% / 1.38% | 0 |  |
| phantom | 5 | hsv_cc (sim) | 77 | 76 (98.7%) | 93.67% / 2.10% | 3 (3.9%) | 2.56% / 1.31% | 77 | 0 (0.0%) | 0.17% / 1.36% | 2 |  |

## 2. Ablations (10 FPS & 25 FPS Stress Subset, Detections: `hsv_cc (sim)`)

| Scenario | FPS | Det Backend | Variant | GT | Pred | Err (%) | Obj MAPE | IDSw |
|---|---:|---|---|---:|---:|---:|---:|---:|
| touching | 25 | hsv_cc (sim) | B full | 95 | 95 | 0 (0.0%) | 1.21% | 0 |
| touching | 25 | hsv_cc (sim) | B1 no_flux | 95 | 65 | 30 (31.6%) | 1.18% | 0 |
| touching | 25 | hsv_cc (sim) | B2 no_pred_count | 95 | 95 | 0 (0.0%) | 1.21% | 0 |
| touching | 25 | hsv_cc (sim) | B3 pixel_assoc | 95 | 95 | 0 (0.0%) | 1.21% | 0 |
| touching | 10 | hsv_cc (sim) | B full | 95 | 95 | 0 (0.0%) | 1.22% | 0 |
| touching | 10 | hsv_cc (sim) | B1 no_flux | 95 | 65 | 30 (31.6%) | 1.16% | 0 |
| touching | 10 | hsv_cc (sim) | B2 no_pred_count | 95 | 95 | 0 (0.0%) | 1.22% | 0 |
| touching | 10 | hsv_cc (sim) | B3 pixel_assoc | 95 | 95 | 0 (0.0%) | 1.21% | 1 |
| stop_start | 25 | hsv_cc (sim) | B full | 72 | 72 | 0 (0.0%) | 2.35% | 0 |
| stop_start | 25 | hsv_cc (sim) | B1 no_flux | 72 | 72 | 0 (0.0%) | 2.35% | 0 |
| stop_start | 25 | hsv_cc (sim) | B2 no_pred_count | 72 | 72 | 0 (0.0%) | 2.35% | 0 |
| stop_start | 25 | hsv_cc (sim) | B3 pixel_assoc | 72 | 72 | 0 (0.0%) | 2.35% | 0 |
| stop_start | 10 | hsv_cc (sim) | B full | 72 | 72 | 0 (0.0%) | 3.85% | 0 |
| stop_start | 10 | hsv_cc (sim) | B1 no_flux | 72 | 72 | 0 (0.0%) | 3.85% | 0 |
| stop_start | 10 | hsv_cc (sim) | B2 no_pred_count | 72 | 72 | 0 (0.0%) | 3.85% | 0 |
| stop_start | 10 | hsv_cc (sim) | B3 pixel_assoc | 72 | 72 | 0 (0.0%) | 3.85% | 0 |
| detector_dropout | 25 | hsv_cc (sim) | B full | 77 | 77 | 0 (0.0%) | 1.67% | 8 |
| detector_dropout | 25 | hsv_cc (sim) | B1 no_flux | 77 | 77 | 0 (0.0%) | 1.67% | 8 |
| detector_dropout | 25 | hsv_cc (sim) | B2 no_pred_count | 77 | 57 | 20 (26.0%) | 1.61% | 8 |
| detector_dropout | 25 | hsv_cc (sim) | B3 pixel_assoc | 77 | 52 | 25 (32.5%) | 1.44% | 122 |
| detector_dropout | 10 | hsv_cc (sim) | B full | 77 | 77 | 0 (0.0%) | 1.89% | 14 |
| detector_dropout | 10 | hsv_cc (sim) | B1 no_flux | 77 | 77 | 0 (0.0%) | 1.89% | 14 |
| detector_dropout | 10 | hsv_cc (sim) | B2 no_pred_count | 77 | 39 | 38 (49.4%) | 1.69% | 14 |
| detector_dropout | 10 | hsv_cc (sim) | B3 pixel_assoc | 77 | 32 | 45 (58.4%) | 1.20% | 506 |
