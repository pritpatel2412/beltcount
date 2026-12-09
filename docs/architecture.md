# `beltcount` Architecture

```mermaid
flowchart LR
    CAP["FrameCapture (RTSP/File, real dt)"] --> PREP["Preprocess (<=720p, Sobel Grad)"]
    PREP --> MOT["BeltMotionEstimator (LK+RANSAC, F1-F3) -> v_belt, S(t)"]
    MOT --> STATE["BeltStateMachine (RUNNING/SLOW/STOPPED/REVERSED)"]
    PREP --> DET["Detector (YOLO26n ONNX | HSV+CC, stride k)"]
    DET --> SPLIT["Touching Splitter (len_X > 1.5 L_med)"]
    MOT --> LED["BeltLedger (b = X_img - S(t), predict cross, v_obj, slip)"]
    STATE --> LED
    SPLIT --> LED
    DET --> FLUX["FluxCounter (line occupancy integral dS)"]
    MOT --> FLUX
    STATE --> FLUX
    LED --> REC["CountReconciler -> count, count_conf"]
    FLUX --> REC
    REC --> ANA["BeltAnalytics (30s/5m opm, util %, expected alert)"]
    ANA --> OUT["HUD MP4 + events.jsonl + per_frame.csv + summary.json"]
```
