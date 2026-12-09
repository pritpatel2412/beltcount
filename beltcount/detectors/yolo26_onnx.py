"""YOLO26n ONNX Runtime CPU detector backend (NMS-free primary + raw fallback)."""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from beltcount.config import DetectorConfig
from beltcount.detectors.base import Det


def _letterbox(
    frame: np.ndarray, new_shape: int
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize with unchanged aspect ratio and pad to (new_shape, new_shape)."""
    h, w = frame.shape[:2]
    r = min(new_shape / h, new_shape / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw, dh = (new_shape - nw) * 0.5, (new_shape - nh) * 0.5
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR) if (w, h) != (nw, nh) else frame
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return padded, r, (dw, dh)


class Yolo26OnnxDetector:
    """CPU-only ONNX Runtime detector for YOLO26n (NMS-free end2end or raw YOLO output)."""

    def __init__(
        self,
        cfg: DetectorConfig | None = None,
        roi_mask: np.ndarray | None = None,
        num_threads: int | None = None,
    ) -> None:
        self.cfg = cfg or DetectorConfig(backend="yolo26_onnx")
        self.roi_mask = roi_mask
        model_path = Path(self.cfg.model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"ONNX model not found at '{model_path}'. Run scripts/fetch_weights.sh or tools/export_onnx.py first."
            )

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        threads = num_threads if num_threads is not None else min(4, os.cpu_count() or 4)
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape
        if len(shape) == 4 and isinstance(shape[2], int) and shape[2] > 0:
            self.imgsz = int(shape[2])
        else:
            self.imgsz = int(self.cfg.imgsz)
        self._allowed = set(int(c) for c in self.cfg.classes) if self.cfg.classes else None

    def _keep_in_roi(self, x1: float, y1: float, x2: float, y2: float) -> bool:
        if self.roi_mask is None:
            return True
        h, w = self.roi_mask.shape[:2]
        cx = int(np.clip(round((x1 + x2) * 0.5), 0, w - 1))
        by = int(np.clip(round(y2), 0, h - 1))
        return bool(self.roi_mask[by, cx] > 0)

    def _decode_end2end(
        self, preds: np.ndarray, r: float, pad: tuple[float, float], hw: tuple[int, int]
    ) -> list[Det]:
        """Decode (N, 6) [x1, y1, x2, y2, conf, cls] NMS-free predictions."""
        h, w = hw
        dw, dh = pad
        dets: list[Det] = []
        # Handle normalized [0..1] boxes only when confident predictions exist and max <= 1.05
        valid_rows = preds[preds[:, 4] >= self.cfg.conf_thresh]
        if len(valid_rows) == 0:
            return dets
        coords_norm = float(np.max(valid_rows[:, :4])) <= 1.05
        scale_in = float(self.imgsz) if coords_norm else 1.0
        for row in valid_rows:
            conf = float(row[4])
            cls_id = int(round(float(row[5])))
            if conf < self.cfg.conf_thresh:
                continue
            if self._allowed is not None and cls_id not in self._allowed:
                continue
            x1 = float(np.clip((row[0] * scale_in - dw) / r, 0, w - 1))
            y1 = float(np.clip((row[1] * scale_in - dh) / r, 0, h - 1))
            x2 = float(np.clip((row[2] * scale_in - dw) / r, 0, w - 1))
            y2 = float(np.clip((row[3] * scale_in - dh) / r, 0, h - 1))
            if x2 - x1 < 4 or y2 - y1 < 4 or not self._keep_in_roi(x1, y1, x2, y2):
                continue
            dets.append(Det(x1=x1, y1=y1, x2=x2, y2=y2, conf=conf, cls=cls_id))
        return dets

    def _decode_raw_nms(
        self, arr: np.ndarray, r: float, pad: tuple[float, float], hw: tuple[int, int]
    ) -> list[Det]:
        """Decode (N, 4+C) raw YOLO head output using OpenCV NMSBoxes fallback."""
        h, w = hw
        dw, dh = pad
        boxes_xywh: list[list[float]] = []
        scores: list[float] = []
        cls_ids: list[int] = []
        for row in arr:
            cls_scores = row[4:]
            cls_id = int(np.argmax(cls_scores))
            conf = float(cls_scores[cls_id])
            if conf < self.cfg.conf_thresh:
                continue
            if self._allowed is not None and cls_id not in self._allowed:
                continue
            cx, cy, bw, bh = row[:4]
            x1 = float(np.clip(((cx - bw * 0.5) - dw) / r, 0, w - 1))
            y1 = float(np.clip(((cy - bh * 0.5) - dh) / r, 0, h - 1))
            x2 = float(np.clip(((cx + bw * 0.5) - dw) / r, 0, w - 1))
            y2 = float(np.clip(((cy + bh * 0.5) - dh) / r, 0, h - 1))
            boxes_xywh.append([x1, y1, max(1.0, x2 - x1), max(1.0, y2 - y1)])
            scores.append(conf)
            cls_ids.append(cls_id)

        if not boxes_xywh:
            return []
        keep = cv2.dnn.NMSBoxes(boxes_xywh, scores, self.cfg.conf_thresh, 0.45)
        dets: list[Det] = []
        for idx in np.asarray(keep).ravel():
            bx, by, bw, bh = boxes_xywh[int(idx)]
            if self._keep_in_roi(bx, by, bx + bw, by + bh):
                dets.append(Det(bx, by, bx + bw, by + bh, scores[int(idx)], cls_ids[int(idx)]))
        return dets

    def detect(self, frame: np.ndarray) -> list[Det]:
        """Run ONNX inference on BGR frame and return pixel-space Det list."""
        h, w = frame.shape[:2]
        padded, r, pad = _letterbox(frame, self.imgsz)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) * (1.0 / 255.0)
        out = self.session.run(None, {self.input_name: blob[None, ...]})[0]
        arr = np.squeeze(out, axis=0) if out.ndim == 3 else out

        if arr.ndim == 2 and arr.shape[1] == 6:
            return self._decode_end2end(arr, r, pad, (h, w))
        if arr.ndim == 2 and arr.shape[0] < arr.shape[1]:
            arr = arr.T
        return self._decode_raw_nms(arr, r, pad, (h, w))
