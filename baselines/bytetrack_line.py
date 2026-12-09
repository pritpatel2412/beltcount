"""Baseline A: Ultralytics ByteTrack + pixel-space line crossing (shared homography speeds)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np

from beltcount.calib import BeltCalibration
from beltcount.detectors.base import Det


class _DetResults:
    """Minimal Results-like container accepted by Ultralytics BYTETracker."""

    def __init__(self, xywh: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xywh = xywh
        self.conf = conf
        self.cls = cls

    @classmethod
    def from_dets(cls_type, dets: Sequence[Det]) -> _DetResults:
        if not dets:
            return cls_type(
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
            )
        xywh = np.array(
            [[(d.x1 + d.x2) * 0.5, (d.y1 + d.y2) * 0.5, max(1.0, d.x2 - d.x1), max(1.0, d.y2 - d.y1)] for d in dets],
            dtype=np.float32,
        )
        conf = np.array([d.conf for d in dets], dtype=np.float32)
        cls_arr = np.array([d.cls for d in dets], dtype=np.float32)
        return cls_type(xywh, conf, cls_arr)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, mask: np.ndarray) -> _DetResults:
        return _DetResults(self.xywh[mask], self.conf[mask], self.cls[mask])


@dataclass
class BaselineTrack:
    id: int
    bbox: tuple[float, float, float, float]


class ByteTrackLineBaseline:
    """Baseline A: ByteTrack + pixel-space line crossing + shared homography track speeds."""

    def __init__(
        self,
        calib: BeltCalibration,
        fps: float = 25.0,
        track_high_thresh: float = 0.45,
        track_low_thresh: float = 0.10,
        new_track_thresh: float = 0.50,
        track_buffer: int | None = None,
        match_thresh: float = 0.80,
        fuse_score: bool = True,
    ) -> None:
        os.environ.setdefault("YOLO_CONFIG_DIR", str(Path("results/tmp/ultralytics").resolve()))
        from ultralytics.trackers.byte_tracker import BYTETracker

        self.calib = calib
        buf = int(track_buffer) if track_buffer is not None else max(8, int(round(fps)))
        args = SimpleNamespace(
            track_high_thresh=float(track_high_thresh),
            track_low_thresh=float(track_low_thresh),
            new_track_thresh=float(new_track_thresh),
            track_buffer=buf,
            match_thresh=float(match_thresh),
            fuse_score=bool(fuse_score),
        )
        self.tracker = BYTETracker(args)

        # Compute pixel-space line normal pointing along +X belt travel
        p0, p1 = self.calib.count_line_px[0], self.calib.count_line_px[1]
        self._line_origin = p0.astype(np.float64)
        tangent = p1 - p0
        tangent /= max(float(np.linalg.norm(tangent)), 1e-6)
        n = np.array([-tangent[1], tangent[0]], dtype=np.float64)
        plus_x_px = self.calib.belt_to_pixel(np.array([[self.calib.count_line_X + 0.1, 0.25]], dtype=np.float64))[0]
        if float(np.dot(plus_x_px - self._line_origin, n)) < 0.0:
            n = -n
        self._line_normal = n

        self._prev_pos: dict[int, tuple[float, float, float]] = {}  # tid -> (t, belt_x, side)
        self._counted_ids: set[int] = set()
        self.count: int = 0
        self.total_tracks_seen: int = 0
        self.count_events: list[dict[str, Any]] = []

    def step(self, t: float, dets: Sequence[Det]) -> tuple[int, float, list[BaselineTrack]]:
        """Update ByteTrack and return (count, v_belt_est, active_tracks)."""
        res = _DetResults.from_dets(dets)
        tracked = self.tracker.update(res)
        tracks: list[BaselineTrack] = []
        track_speeds: list[float] = []

        if len(tracked) > 0:
            self.total_tracks_seen += len(tracked)
            bottoms = np.array([[(float(r[0]) + float(r[2])) * 0.5, float(r[3])] for r in tracked], dtype=np.float64)
            belt_pts = self.calib.pixel_to_belt(bottoms)
        else:
            belt_pts = np.zeros((0, 2), dtype=np.float64)

        for idx_row, row in enumerate(tracked):
            x1, y1, x2, y2, tid = float(row[0]), float(row[1]), float(row[2]), float(row[3]), int(row[4])
            cx, cy = (x1 + x2) * 0.5, float(y2)
            belt_x = float(belt_pts[idx_row, 0])
            side = float(np.dot(np.array([cx, cy]) - self._line_origin, self._line_normal))
            tracks.append(BaselineTrack(id=tid, bbox=(x1, y1, x2, y2)))

            if tid in self._prev_pos:
                prev_t, prev_x, prev_side = self._prev_pos[tid]
                dt = max(t - prev_t, 1e-4)
                v_obj = float((belt_x - prev_x) / dt)
                track_speeds.append(v_obj)
                if prev_side < 0.0 <= side and tid not in self._counted_ids:
                    self._counted_ids.add(tid)
                    self.count += 1
                    self.count_events.append({"t": t, "id": tid, "v_obj": v_obj})

            self._prev_pos[tid] = (t, belt_x, side)

        v_belt = float(np.median(track_speeds)) if track_speeds else 0.0
        return self.count, v_belt, tracks
