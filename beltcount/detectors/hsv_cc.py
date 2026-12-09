"""HSV saturation/value connected-component detector for colored objects and sim."""

from __future__ import annotations

import cv2
import numpy as np

from beltcount.config import DetectorConfig
from beltcount.detectors.base import Det


class HsvCcDetector:
    """Fast CPU foreground detector using HSV thresholding and connected components."""

    def __init__(self, cfg: DetectorConfig | None = None, roi_mask: np.ndarray | None = None) -> None:
        self.cfg = cfg or DetectorConfig()
        self.roi_mask = roi_mask
        self._lower = np.asarray(self.cfg.hsv_lower, dtype=np.uint8)
        self._upper = np.asarray(self.cfg.hsv_upper, dtype=np.uint8)
        self._kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    def detect(self, frame: np.ndarray) -> list[Det]:
        """Detect foreground colored objects inside optional belt ROI."""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self._lower, self._upper)
        if self.roi_mask is not None:
            mask = cv2.bitwise_and(mask, self.roi_mask)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel, iterations=1)

        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        dets: list[Det] = []
        min_area = int(self.cfg.min_area_px)
        sat_ch = hsv[:, :, 1]

        for lbl in range(1, n_labels):
            x, y, w, h, area = stats[lbl]
            if int(area) < min_area or w < 6 or h < 6:
                continue
            roi_sat = sat_ch[y : y + h, x : x + w]
            comp_mask = labels[y : y + h, x : x + w] == lbl
            mean_sat = float(roi_sat[comp_mask].mean()) if np.any(comp_mask) else 128.0
            conf = float(min(0.99, 0.55 + 0.44 * min(1.0, mean_sat / 180.0)))
            if conf < self.cfg.conf_thresh:
                continue
            dets.append(
                Det(
                    x1=float(x),
                    y1=float(y),
                    x2=float(x + w),
                    y2=float(y + h),
                    conf=conf,
                    cls=0,
                )
            )
        dets.sort(key=lambda d: d.x1)
        return dets
