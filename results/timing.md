# Stage Timing (`results/timing.md`)

- **Commit**: `4c886e7` | **CPU**: `13th Gen Intel(R) Core(TM) i5-1335U` (`12` logical cores, `workers=4`) | **Python**: `3.11.18` | **Duration/clip**: `120.0 s` | **Seeds**: fixed (`101..108`) | **Eval runtime**: `798.3 s`

| Stage | Median (ms) | p95 (ms) | Notes |
|---|---:|---:|---|
| `motion` | 14.00 | 19.71 | 720p CPU |
| `state` | 0.00 | 0.00 | 720p CPU |
| `detect_hsv_cc` | 4.52 | 5.25 | 720p CPU |
| `ledger` | 0.02 | 0.03 | 720p CPU |
| `hud` | 1.27 | 2.16 | 720p CPU |
| `detect_yolo26n_640` | 45.63 | 48.26 | 720p CPU |
| `detect_yolo26n_480` | 26.85 | 28.61 | 720p CPU |
