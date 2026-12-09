"""Manual replay ground-truth count annotator (press SPACE on crossing -> gt_counts.csv)."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Sequence

import cv2


def annotate_video(video_path: str | Path, out_csv: str | Path) -> Path:
    """Replay video and record SPACEBAR crossing timestamps to CSV."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    delay_ms = max(1, int(round(1000.0 / fps)))

    events: list[tuple[int, float, int]] = []
    idx = 0
    win = "annotate_counts (SPACE=count, Q/ESC=finish)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t_sec = float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
            if t_sec <= 0.0 and idx > 0:
                t_sec = idx / fps
            disp = frame.copy()
            cv2.putText(disp, f"Frame {idx} t={t_sec:.2f}s | GT Count={len(events)}", (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.imshow(win, disp)
            key = cv2.waitKey(delay_ms) & 0xFF
            if key == 32:
                events.append((idx, round(t_sec, 4), len(events) + 1))
            elif key in (ord("q"), ord("Q"), 27):
                break
            idx += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()

    out = Path(out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["frame", "t", "cum_count"])
        w.writerows(events)
    print(f"Saved {len(events)} GT crossings to {out}")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.annotate_counts")
    parser.add_argument("video", help="Input video path")
    parser.add_argument("--out", default="gt_counts.csv", help="Output CSV path")
    args = parser.parse_args(argv)
    annotate_video(args.video, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
