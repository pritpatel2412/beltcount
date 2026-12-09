"""Threaded video/RTSP frame capture with real timestamps and drop-oldest live queue."""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


@dataclass
class FramePacket:
    """Captured frame with real timestamp in seconds."""

    frame: np.ndarray
    t: float
    frame_idx: int


def _resize_max(frame: np.ndarray, max_w: int, max_h: int) -> np.ndarray:
    """Downscale frame if it exceeds max_w x max_h while keeping aspect ratio."""
    h, w = frame.shape[:2]
    if w <= max_w and h <= max_h:
        return frame
    scale = min(max_w / w, max_h / h)
    nw, nh = max(2, int(round(w * scale))), max(2, int(round(h * scale)))
    return cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)


class FrameCapture:
    """Threaded OpenCV reader using drop-oldest for live RTSP and lossless prefetch for files."""

    def __init__(
        self,
        source: str | int,
        max_width: int = 1280,
        max_height: int = 720,
        fps_hint: float = 25.0,
        fps_cap: float | None = None,
    ) -> None:
        self.source = source
        self.max_width = int(max_width)
        self.max_height = int(max_height)
        self.fps_hint = max(float(fps_hint), 1.0)
        self.fps_cap = float(fps_cap) if fps_cap and fps_cap > 0 else None

        src_str = str(source)
        self.is_live = isinstance(source, int) or src_str.isdigit() or src_str.startswith(("rtsp://", "http://", "https://"))
        cap_arg: str | int = int(src_str) if isinstance(source, str) and src_str.isdigit() else source
        self._cap = cv2.VideoCapture(cap_arg)
        if not self._cap.isOpened():
            raise FileNotFoundError(f"Unable to open video source: {source}")

        reported_fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.source_fps = reported_fps if reported_fps > 0.5 else self.fps_hint
        raw_count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.total_frames = raw_count if (not self.is_live and raw_count > 0) else 0
        self._queue: queue.Queue[FramePacket | None] = queue.Queue(maxsize=2 if self.is_live else 8)
        self._stop_evt = threading.Event()
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._started = False

    def _put_live(self, pkt: FramePacket) -> None:
        while not self._stop_evt.is_set():
            try:
                self._queue.put(pkt, timeout=0.05)
                return
            except queue.Full:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass

    def _reader_loop(self) -> None:
        t0 = time.monotonic()
        prev_t = -1.0
        idx = 0
        try:
            while not self._stop_evt.is_set():
                ok, frame = self._cap.read()
                if not ok:
                    break
                if self.is_live:
                    t_now = time.monotonic() - t0
                else:
                    pos_ms = float(self._cap.get(cv2.CAP_PROP_POS_MSEC))
                    t_now = pos_ms / 1000.0
                    if idx == 0 and t_now < 0.0:
                        t_now = 0.0
                    elif idx > 0 and t_now <= prev_t:
                        t_now = prev_t + 1.0 / self.source_fps
                prev_t = t_now
                frame = _resize_max(frame, self.max_width, self.max_height)
                pkt = FramePacket(frame=frame, t=t_now, frame_idx=idx)
                idx += 1
                if self.is_live:
                    self._put_live(pkt)
                else:
                    while not self._stop_evt.is_set():
                        try:
                            self._queue.put(pkt, timeout=0.1)
                            break
                        except queue.Full:
                            continue
        finally:
            while True:
                try:
                    self._queue.put(None, timeout=0.1)
                    break
                except queue.Full:
                    if self.is_live:
                        try:
                            self._queue.get_nowait()
                        except queue.Empty:
                            pass
                    elif self._stop_evt.is_set():
                        break

    def start(self) -> FrameCapture:
        if not self._started:
            self._started = True
            self._thread.start()
        return self

    def __iter__(self) -> Iterator[FramePacket]:
        self.start()
        last_yield_t: float | None = None
        min_dt = (1.0 / self.fps_cap) - 1e-6 if self.fps_cap else 0.0
        while True:
            pkt = self._queue.get()
            if pkt is None:
                break
            if self.fps_cap and last_yield_t is not None and (pkt.t - last_yield_t) < min_dt:
                continue
            last_yield_t = pkt.t
            yield pkt

    def stop(self) -> None:
        self._stop_evt.set()
        if self._started and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._cap.isOpened():
            self._cap.release()

    def __enter__(self) -> FrameCapture:
        return self.start()

    def __exit__(self, *_: object) -> None:
        self.stop()
