#!/usr/bin/env bash
# Fetch and export YOLO26n ONNX model weights locally (weights/*.onnx are gitignored).
set -euo pipefail

IMGSZ="${1:-640}"
OUT="${2:-weights/yolo26n.onnx}"

python -m tools.export_onnx --model yolo26n.pt --imgsz "$IMGSZ" --out "$OUT"
echo "Ready: $OUT"
