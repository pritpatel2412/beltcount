# Edge Optimization Benchmark (`results/edge_bench.md`)

- **Commit**: `101be76` | **ONNX Runtime**: `1.32.0` (`CPUExecutionProvider`, 4 threads) | **OS/Arch**: `Windows AMD64`
- **Held-out sample**: `bus.jpg, zidane.jpg` (`2` images; real conveyor count delta pending `samples/real/`)

| Model Variant | Size (MB) | Median (ms) | p95 (ms) | Speedup vs FP32 | Held-out Det Count | Mean Conf Delta |
|---|---:|---:|---:|---:|---:|---:|
| `yolo26n` FP32 (640) | 9.98 | 46.82 | 59.53 | 1.00× | 8 | +0.0000 |
| `yolo26n` INT8 QDQ (640) | 3.02 | 48.65 | 65.55 | 0.96× | 8 (delta +0) | -0.0039 |
| `yolo26n` FP32 (480) | 9.91 | 28.19 | 34.52 | 1.00× | 7 | +0.0000 |
| `yolo26n` INT8 QDQ (480) | 2.95 | 27.81 | 32.13 | 1.01× | 7 (delta +0) | -0.0013 |

## Engineering Takeaway
- Static U8S8 QDQ INT8 shrinks weights ~3.3x (`9.98 MB -> 3.02 MB`) with `0` held-out count delta and `< 0.004` confidence shift.
- On default ONNX Runtime `CPUExecutionProvider` (without `OpenVINOExecutionProvider`), Q/DQ nodes add slight overhead (0.96x at 640, 1.01x at 480), so **`imgsz=480` FP32 (`28.19 ms`, 1.66x faster than 640) + `det_stride=2-3`** is the practical CPU latency win.
