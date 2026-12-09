"""Common detector interface and detection dataclass."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass
class Det:
    """Single 2D object detection in image pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    cls: int
    split: bool = False
    split_idx: int = 0

    @property
    def bottom_center(self) -> tuple[float, float]:
        """Ground-plane contact point (bottom-centre of bbox)."""
        return ((self.x1 + self.x2) * 0.5, float(self.y2))

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


class Detector(Protocol):
    """Protocol implemented by all object detection backends."""

    def detect(self, frame: np.ndarray) -> list[Det]:
        """Return detections for a BGR image frame."""
        ...
