#!/usr/bin/env bash
# Downscale raw smartphone footage to CCTV-like 720p H.264 clip (default 10 fps, CRF 28).
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 <input_raw.mp4> <output_cctv.mp4> [fps=10]" >&2
  exit 1
fi

IN="$1"
OUT="$2"
FPS="${3:-10}"

ffmpeg -y -i "$IN" -vf "scale=1280:-2,fps=${FPS}" -c:v libx264 -crf 28 -preset veryfast -pix_fmt yuv420p -an "$OUT"
echo "Wrote $OUT (1280px wide, ${FPS} fps, CRF 28)"
