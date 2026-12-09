"""Homography calibration, coordinate transforms, ROI masks, and belt-axis alignment."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from beltcount.config import CalibConfig


def compute_a4_homography(
    px4: Sequence[Sequence[float]],
    target_size: tuple[float, float] = (0.297, 0.210),
) -> np.ndarray:
    """Compute 3x3 pixel -> belt-plane (metres) homography from 4 A4 corners (TL, TR, BR, BL)."""
    if len(px4) != 4:
        raise ValueError(f"Expected 4 A4 corners, got {len(px4)}")
    w_m, h_m = float(target_size[0]), float(target_size[1])
    src = np.asarray(px4, dtype=np.float32).reshape(4, 2)
    dst = np.array([[0.0, 0.0], [w_m, 0.0], [w_m, h_m], [0.0, h_m]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src, dst).astype(np.float64)
    if abs(H[2, 2]) > 1e-12:
        H /= H[2, 2]
    return H


@dataclass
class BeltCalibration:
    """Coordinate mapper between camera pixels and aligned belt-plane metres."""

    H: np.ndarray
    roi_poly_px: np.ndarray
    count_line_px: np.ndarray
    count_line_X: float
    belt_axis_rad: float = 0.0
    fps_hint: float = 25.0
    v_nominal_mps: float | None = None
    L_nominal_m: float | None = None
    W_obj_m: float = 0.12

    def __post_init__(self) -> None:
        self.H = np.asarray(self.H, dtype=np.float64).reshape(3, 3)
        self.H_inv = np.linalg.inv(self.H)
        self.roi_poly_px = np.asarray(self.roi_poly_px, dtype=np.float64).reshape(-1, 2)
        self.count_line_px = np.asarray(self.count_line_px, dtype=np.float64).reshape(-1, 2)
        if len(self.count_line_px) == 2:
            self.recompute_count_line_x()

    @classmethod
    def from_config(cls, cfg: CalibConfig) -> BeltCalibration:
        """Construct BeltCalibration from CalibConfig."""
        if cfg.H is None:
            raise ValueError("Calibration matrix H is missing in config; run tools/calibrate.py first.")
        roi = cfg.roi_poly if cfg.roi_poly else []
        line = cfg.count_line_px if cfg.count_line_px else []
        return cls(
            H=np.asarray(cfg.H, dtype=np.float64),
            roi_poly_px=np.asarray(roi, dtype=np.float64) if roi else np.empty((0, 2), dtype=np.float64),
            count_line_px=np.asarray(line, dtype=np.float64) if line else np.empty((0, 2), dtype=np.float64),
            count_line_X=float(cfg.count_line_X),
            belt_axis_rad=float(cfg.belt_axis_rad),
            fps_hint=float(cfg.fps_hint),
            v_nominal_mps=cfg.v_nominal_mps,
            L_nominal_m=cfg.L_nominal_m,
            W_obj_m=float(cfg.W_obj_m),
        )

    def write_to_config(self, cfg: CalibConfig) -> CalibConfig:
        """Sync calibrated parameters back into CalibConfig."""
        if not isinstance(cfg, CalibConfig):
            raise TypeError(f"Expected CalibConfig, got {type(cfg).__name__}")
        cfg.H = [[float(v) for v in row] for row in self.H]
        cfg.roi_poly = [[float(p[0]), float(p[1])] for p in self.roi_poly_px]
        cfg.count_line_px = [[float(p[0]), float(p[1])] for p in self.count_line_px]
        cfg.count_line_X = float(self.count_line_X)
        cfg.belt_axis_rad = float(self.belt_axis_rad)
        cfg.fps_hint = float(self.fps_hint)
        cfg.v_nominal_mps = self.v_nominal_mps
        cfg.L_nominal_m = self.L_nominal_m
        cfg.W_obj_m = float(self.W_obj_m)
        return cfg

    def _rot_matrix(self, angle_rad: float) -> np.ndarray:
        c, s = math.cos(angle_rad), math.sin(angle_rad)
        return np.array([[c, -s], [s, c]], dtype=np.float64)

    def pixel_to_belt(self, pts_px: np.ndarray) -> np.ndarray:
        """Map (N, 2) pixel coordinates -> (N, 2) axis-aligned belt-plane metres (X, Y)."""
        arr = np.asarray(pts_px, dtype=np.float64).reshape(-1, 2)
        if len(arr) == 0:
            return arr
        rect = cv2.perspectiveTransform(arr.reshape(1, -1, 2), self.H)[0]
        if abs(self.belt_axis_rad) > 1e-9:
            rect = rect @ self._rot_matrix(-self.belt_axis_rad).T
        return rect

    def belt_to_pixel(self, pts_m: np.ndarray) -> np.ndarray:
        """Map (N, 2) aligned belt-plane metres -> (N, 2) camera pixel coordinates."""
        arr = np.asarray(pts_m, dtype=np.float64).reshape(-1, 2)
        if len(arr) == 0:
            return arr
        rect = arr @ self._rot_matrix(self.belt_axis_rad).T if abs(self.belt_axis_rad) > 1e-9 else arr
        return cv2.perspectiveTransform(rect.reshape(1, -1, 2), self.H_inv)[0]

    def recompute_count_line_x(self) -> float:
        """Recompute count_line_X from count_line_px in the current axis-aligned frame."""
        if len(self.count_line_px) != 2:
            return self.count_line_X
        belt_pts = self.pixel_to_belt(self.count_line_px)
        self.count_line_X = float(np.mean(belt_pts[:, 0]))
        return self.count_line_X

    def update_axis_alignment(self, delta_rad: float) -> float:
        """Rotate belt travel axis by delta_rad and update count_line_X consistently."""
        self.belt_axis_rad = float(self.belt_axis_rad + delta_rad)
        self.recompute_count_line_x()
        return self.belt_axis_rad

    def roi_mask(self, height: int, width: int) -> np.ndarray:
        """Return uint8 mask (255 inside ROI polygon, 0 outside)."""
        mask = np.zeros((height, width), dtype=np.uint8)
        if len(self.roi_poly_px) >= 3:
            poly = np.rint(self.roi_poly_px).astype(np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(mask, [poly], 255)
        else:
            mask[:, :] = 255
        return mask

    def roi_belt_bounds(self, frame_shape: tuple[int, int] | None = None) -> tuple[float, float, float, float]:
        """Return (x_min, x_max, y_min, y_max) of belt ROI in aligned belt metres."""
        pts = self.roi_poly_px
        if len(pts) < 3:
            if frame_shape is None:
                return (0.0, 1.6, 0.0, 0.5)
            h, w = frame_shape
            pts = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float64)
        belt_pts = self.pixel_to_belt(pts)
        return (
            float(belt_pts[:, 0].min()),
            float(belt_pts[:, 0].max()),
            float(belt_pts[:, 1].min()),
            float(belt_pts[:, 1].max()),
        )

    def rectified_warp_matrix(self, out_width: int = 384, out_height: int = 128) -> tuple[np.ndarray, float]:
        """Build 3x3 pixel -> rectified top-view patch homography and px_per_m scale."""
        x_min, x_max, y_min, y_max = self.roi_belt_bounds()
        dx = max(x_max - x_min, 0.1)
        dy = max(y_max - y_min, 0.1)
        px_per_m = min(out_width / dx, out_height / dy)

        c, s = math.cos(-self.belt_axis_rad), math.sin(-self.belt_axis_rad)
        R3 = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        S3 = np.array(
            [[px_per_m, 0.0, -x_min * px_per_m], [0.0, px_per_m, -y_min * px_per_m], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        return S3 @ R3 @ self.H, float(px_per_m)
