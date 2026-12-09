# Stage Timing (`results/timing.md`)

- **Commit**: `4cccaa1` | **CPU**: `13th Gen Intel(R) Core(TM) i5-1335U` (`12` logical cores, `workers=4`) | **Python**: `3.11.18` | **Duration/clip**: `120.0 s` | **Seeds**: fixed (`101..108`) | **Eval runtime**: `1368.1 s`

| Stage | Median (ms) | p95 (ms) | Notes |
|---|---:|---:|---|
| `motion` | 14.05 | 22.07 | 720p CPU |
| `state` | 0.00 | 0.00 | 720p CPU |
| `detect_hsv_cc` | 4.44 | 6.73 | 720p CPU |
| `ledger` | 0.02 | 0.03 | 720p CPU |
| `hud` | 1.58 | 3.24 | 720p CPU |
| `detect_yolo26n_640` | 49.91 | 59.95 | 720p CPU |
| `detect_yolo26n_480` | 26.77 | 30.68 | 720p CPU |
