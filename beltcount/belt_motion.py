"""Belt speed estimator and odometer using gradient LK+RANSAC and F1-F3 fallbacks."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from beltcount.calib import BeltCalibration
from beltcount.config import MotionConfig, PreprocessConfig


@dataclass
class MotionEstimate:
    """Output of BeltMotionEstimator for one video frame."""

    t: float
    dt: float
    v_belt: float
    v_raw: float
    dS: float
    S: float
    conf: float
    source: str  # "LK" | "F1_PHASE" | "F2_LEDGER" | "F3_HOLD" | "INIT"
    n_features: int
    n_inliers: int
    flags: list[str] = field(default_factory=list)
    light_freeze_active: bool = False
    mean_dx_px: float = 0.0
    mean_dy_belt: float = 0.0


def compute_gradient_image(
    frame_bgr: np.ndarray,
    roi_mask: np.ndarray | None = None,
    use_clahe: bool = False,
    clahe: cv2.CLAHE | None = None,
) -> tuple[np.ndarray, float]:
    """Return illumination-robust normalized Sobel gradient uint8 image and ROI mean luma."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
    mean_luma = float(cv2.mean(gray, mask=roi_mask)[0]) if roi_mask is not None else float(gray.mean())
    if use_clahe:
        clip = clahe if clahe is not None else cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clip.apply(gray)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    mag_sub = mag[::4, ::4]
    if roi_mask is not None:
        m_sub = roi_mask[::4, ::4] > 0
        sample = mag_sub[m_sub] if np.any(m_sub) else mag_sub.ravel()
    else:
        sample = mag_sub.ravel()
    p99 = float(np.percentile(sample, 99.0)) if sample.size > 0 else 0.0
    # Floor denominator avoids stretching pure sensor noise on featureless belts
    scale = 255.0 / max(p99, 25.0)
    grad_u8 = cv2.convertScaleAbs(mag, alpha=scale)
    return grad_u8, mean_luma


class BeltMotionEstimator:
    """Tracks belt surface motion in metric belt coordinates and integrates odometer S(t)."""

    def __init__(
        self,
        calib: BeltCalibration,
        motion_cfg: MotionConfig | None = None,
        prep_cfg: PreprocessConfig | None = None,
    ) -> None:
        self.calib = calib
        self.cfg = motion_cfg or MotionConfig()
        self.prep_cfg = prep_cfg or PreprocessConfig()
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        self._roi_mask: np.ndarray | None = None
        self._prev_grad: np.ndarray | None = None
        self._prev_pts: np.ndarray | None = None
        self._prev_t: float | None = None
        self._prev_patch: np.ndarray | None = None

        self._H_rect, self._px_per_m = self.calib.rectified_warp_matrix(384, 128)
        self._hann = cv2.createHanningWindow((384, 128), cv2.CV_32F)

        self._v_window: deque[float] = deque(maxlen=max(1, int(self.cfg.median_window)))
        self._v_belt: float = 0.0
        self._has_v_init: bool = False
        self._S: float = 0.0
        self._last_conf: float = 0.0

        self._luma_hist: deque[tuple[float, float]] = deque()
        self._light_freeze_until: float = -1.0

    def reset_odom(self) -> None:
        """Reset odometer S(t) without discarding image calibration."""
        self._S = 0.0

    def _seed_features(self, grad_u8: np.ndarray) -> np.ndarray | None:
        """Detect Shi-Tomasi corners inside belt ROI."""
        if self.cfg.max_features <= 0:
            return None
        pts = cv2.goodFeaturesToTrack(
            grad_u8,
            maxCorners=int(self.cfg.max_features),
            qualityLevel=0.04,
            minDistance=12,
            mask=self._roi_mask,
            blockSize=5,
        )
        return pts

    def _update_light_monitor(self, t: float, luma: float) -> tuple[bool, bool]:
        """Track ROI luma changes over luma_window_s and return (changed_now, freeze_active)."""
        self._luma_hist.append((t, luma))
        cutoff = t - self.cfg.luma_window_s
        while self._luma_hist and self._luma_hist[0][0] < cutoff:
            self._luma_hist.popleft()
        lumas = [v for _, v in self._luma_hist]
        changed = (max(lumas) - min(lumas)) > self.cfg.luma_delta_thresh if len(lumas) >= 2 else False
        if changed:
            self._light_freeze_until = max(self._light_freeze_until, t + self.cfg.light_freeze_s)
        return changed, t < self._light_freeze_until

    def _lk_displacement(
        self, curr_grad: np.ndarray, init_dx_m: float = 0.0
    ) -> tuple[float | None, float, float, int, int, np.ndarray | None]:
        """Estimate metric (dX, dY) via forward-backward LK + MAD outlier rejection."""
        if self._prev_grad is None or self._prev_pts is None or len(self._prev_pts) < 8:
            return None, 0.0, 0.0, 0, 0, None

        lk_params = dict(
            winSize=(21, 21),
            maxLevel=4,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        if abs(init_dx_m) > 1e-4:
            p0_xy = self._prev_pts.reshape(-1, 2).astype(np.float64)
            p1_init = self.calib.belt_to_pixel(self.calib.pixel_to_belt(p0_xy) + np.array([[init_dx_m, 0.0]]))
            p1_seed = p1_init.reshape(-1, 1, 2).astype(np.float32)
            p1, st1, _ = cv2.calcOpticalFlowPyrLK(
                self._prev_grad, curr_grad, self._prev_pts, p1_seed,
                flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **lk_params,
            )
        else:
            p1, st1, _ = cv2.calcOpticalFlowPyrLK(self._prev_grad, curr_grad, self._prev_pts, None, **lk_params)
        if p1 is None or st1 is None:
            return None, 0.0, 0.0, len(self._prev_pts), 0, None
        if abs(init_dx_m) > 1e-4:
            p0_seed = self._prev_pts.copy()
            p0_back, st2, _ = cv2.calcOpticalFlowPyrLK(
                curr_grad, self._prev_grad, p1, p0_seed,
                flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **lk_params,
            )
        else:
            p0_back, st2, _ = cv2.calcOpticalFlowPyrLK(curr_grad, self._prev_grad, p1, None, **lk_params)
        if p0_back is None or st2 is None:
            return None, 0.0, 0.0, len(self._prev_pts), 0, None

        fb_err = np.linalg.norm(self._prev_pts.reshape(-1, 2) - p0_back.reshape(-1, 2), axis=1)
        valid = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb_err < self.cfg.fb_thresh_px)

        h, w = curr_grad.shape[:2]
        p1_xy = p1.reshape(-1, 2)
        in_bounds = (p1_xy[:, 0] >= 0) & (p1_xy[:, 0] < w) & (p1_xy[:, 1] >= 0) & (p1_xy[:, 1] < h)
        valid &= in_bounds
        if self._roi_mask is not None and np.any(valid):
            xi = np.clip(np.rint(p1_xy[:, 0]).astype(int), 0, w - 1)
            yi = np.clip(np.rint(p1_xy[:, 1]).astype(int), 0, h - 1)
            valid &= self._roi_mask[yi, xi] > 0

        n_valid = int(np.sum(valid))
        if n_valid < 6:
            return None, 0.0, 0.0, len(self._prev_pts), 0, None

        p0_good = self._prev_pts.reshape(-1, 2)[valid]
        p1_good = p1_xy[valid]
        d_m = self.calib.pixel_to_belt(p1_good) - self.calib.pixel_to_belt(p0_good)
        dx, dy = d_m[:, 0], d_m[:, 1]

        med_x, med_y = float(np.median(dx)), float(np.median(dy))
        mad_x = float(np.median(np.abs(dx - med_x)))
        mad_y = float(np.median(np.abs(dy - med_y)))
        sig_x = max(1.4826 * mad_x, 0.0025)
        sig_y = max(1.4826 * mad_y, 0.0040)
        inliers = (np.abs(dx - med_x) <= self.cfg.mad_thresh * sig_x) & (
            np.abs(dy - med_y) <= self.cfg.mad_thresh * sig_y
        )
        n_inliers = int(np.sum(inliers))
        if n_inliers < 4:
            return None, 0.0, 0.0, n_valid, n_inliers, None

        dx_med = float(np.median(dx[inliers]))
        dy_med = float(np.median(dy[inliers]))
        inlier_ratio = n_inliers / max(n_valid, 1)
        survive_ratio = n_valid / max(len(self._prev_pts), 1)
        conf = float(inlier_ratio * min(1.0, n_valid / 100.0) * min(1.0, survive_ratio / 0.25))
        kept_pts = p1_good[inliers].reshape(-1, 1, 2).astype(np.float32)
        return dx_med, dy_med, conf, n_valid, n_inliers, kept_pts

    def _phase_correlate_fallback(
        self, curr_grad: np.ndarray, prev_grad: np.ndarray | None = None
    ) -> tuple[float | None, float]:
        """F1 fallback: phase correlation on rectified Hanning-windowed gradient patch."""
        patch = cv2.warpPerspective(curr_grad, self._H_rect, (384, 128)).astype(np.float32)
        if self._prev_patch is None and prev_grad is not None:
            self._prev_patch = cv2.warpPerspective(prev_grad, self._H_rect, (384, 128)).astype(np.float32)
        if self._prev_patch is None:
            self._prev_patch = patch
            return None, 0.0
        # Reject nearly blank patches so sensor noise does not pass as motion
        if float(patch.std()) < 4.0 or float(self._prev_patch.std()) < 4.0:
            self._prev_patch = patch
            return None, 0.0

        p0 = (self._prev_patch - float(self._prev_patch.mean())) * self._hann
        p1 = (patch - float(patch.mean())) * self._hann
        shift, response = cv2.phaseCorrelate(p0, p1)
        self._prev_patch = patch
        dx_m = float(shift[0]) / max(self._px_per_m, 1e-6)
        conf = float(np.clip(response * 1.5, 0.0, 0.85))
        return dx_m, conf

    def _filter_velocity(self, v_raw: float, dt: float) -> float:
        """Apply adaptive median (<=5 samples, <=0.6 s) followed by EMA(alpha=0.4)."""
        self._v_window.append(v_raw)
        win_n = min(len(self._v_window), max(3, int(round(0.25 / max(dt, 0.02)))))
        v_med = float(np.median(list(self._v_window)[-win_n:]))
        if not self._has_v_init:
            self._v_belt = v_med
            self._has_v_init = True
        else:
            a = float(self.cfg.ema_alpha)
            self._v_belt = a * v_med + (1.0 - a) * self._v_belt
        return self._v_belt

    def step(
        self,
        frame_bgr: np.ndarray,
        t: float,
        ledger_v_hint: float | None = None,
    ) -> MotionEstimate:
        """Process one frame and return updated belt velocity and odometer S(t)."""
        if self._roi_mask is None:
            h, w = frame_bgr.shape[:2]
            self._roi_mask = self.calib.roi_mask(h, w)

        grad_u8, luma = compute_gradient_image(
            frame_bgr, self._roi_mask, self.prep_cfg.use_clahe, self._clahe
        )
        light_changed, freeze_active = self._update_light_monitor(t, luma)
        flags: list[str] = ["LIGHT_CHANGE"] if light_changed else []

        if self._prev_t is None:
            self._prev_t = t
            self._prev_grad = grad_u8
            self._prev_pts = self._seed_features(grad_u8)
            n_pts = 0 if self._prev_pts is None else len(self._prev_pts)
            return MotionEstimate(
                t=t, dt=0.0, v_belt=0.0, v_raw=0.0, dS=0.0, S=0.0,
                conf=0.0, source="INIT", n_features=n_pts, n_inliers=0,
                flags=flags, light_freeze_active=freeze_active,
            )

        dt = max(float(t - self._prev_t), 1e-4)
        self._prev_t = t

        f1_res: tuple[float | None, float] | None = None
        n_prev = 0 if self._prev_pts is None else len(self._prev_pts)
        pred_dx = self._v_belt * dt if self._has_v_init else 0.0
        if self.cfg.max_features > 0 and n_prev >= 8 and (abs(pred_dx) > 0.015 or dt >= 0.12):
            dx_f1, conf_f1 = self._phase_correlate_fallback(grad_u8, self._prev_grad)
            f1_res = (dx_f1, conf_f1)
            init_dx = dx_f1 if (dx_f1 is not None and conf_f1 >= 0.25) else 0.0
            dx_lk, dy_lk, conf_lk, n_valid, n_inliers, kept_pts = self._lk_displacement(grad_u8, init_dx_m=init_dx)
        else:
            dx_lk, dy_lk, conf_lk, n_valid, n_inliers, kept_pts = self._lk_displacement(grad_u8)
            if self.cfg.max_features > 0 and n_prev >= 20 and (n_valid < 0.25 * n_prev or conf_lk < 0.25):
                dx_f1, conf_f1 = self._phase_correlate_fallback(grad_u8, self._prev_grad)
                f1_res = (dx_f1, conf_f1)
                if dx_f1 is not None and conf_f1 >= 0.25 and (dx_lk is None or abs(dx_f1 - dx_lk) > 0.015):
                    dx_lk, dy_lk, conf_lk, n_valid, n_inliers, kept_pts = self._lk_displacement(grad_u8, init_dx_m=dx_f1)

        source = "LK"
        if dx_lk is not None and conf_lk >= 0.25:
            dS, conf, dy_out = dx_lk, conf_lk, dy_lk
            self._prev_patch = None
        else:
            if f1_res is None:
                f1_res = self._phase_correlate_fallback(grad_u8, self._prev_grad)
            dx_f1, conf_f1 = f1_res
            if dx_f1 is not None and conf_f1 >= 0.25:
                dS, conf, dy_out = dx_f1, conf_f1, 0.0
                source = "F1_PHASE"
                flags.append("LOW_TEXTURE")
            elif ledger_v_hint is not None:
                dS, conf, dy_out = float(ledger_v_hint) * dt, 0.45, 0.0
                source = "F2_LEDGER"
                flags.append("LOW_TEXTURE")
            else:
                dS = self._v_belt * dt
                conf = float(self._last_conf * math.exp(-dt / max(self.cfg.decay_tau_s, 1e-3)))
                dy_out = 0.0
                source = "F3_HOLD"
                flags.append("LOW_TEXTURE")

        v_raw = dS / dt
        v_filt = self._filter_velocity(v_raw, dt)
        if source == "F3_HOLD":
            v_filt = self._v_belt
        self._S += dS
        self._last_conf = conf

        self._prev_grad = grad_u8
        if light_changed or kept_pts is None or len(kept_pts) < self.cfg.min_features:
            self._prev_pts = self._seed_features(grad_u8)
        else:
            self._prev_pts = kept_pts

        return MotionEstimate(
            t=t,
            dt=dt,
            v_belt=v_filt,
            v_raw=v_raw,
            dS=dS,
            S=self._S,
            conf=conf,
            source=source,
            n_features=n_valid,
            n_inliers=n_inliers,
            flags=flags,
            light_freeze_active=freeze_active,
            mean_dy_belt=dy_out,
        )
