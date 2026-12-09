"""Synthetic conveyor belt simulator emitting H.264 MP4 video and exact ground truth."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

FRAME_W = 1280
FRAME_H = 720
BELT_LEN_M = 1.60
BELT_WID_M = 0.50
PX_PER_M = 600
RECT_W = int(round(BELT_LEN_M * PX_PER_M))
RECT_H = int(round(BELT_WID_M * PX_PER_M))
COUNT_LINE_X = 0.80
ROI_X_MIN = 0.10
ROI_X_MAX = 1.50
ROI_Y_MIN = 0.04
ROI_Y_MAX = 0.46
SUBSTEP_DT = 0.005

PALETTE_BGR: tuple[tuple[int, int, int], ...] = (
    (30, 130, 235),   # orange
    (215, 145, 30),   # blue
    (55, 185, 70),    # green
    (30, 195, 225),   # yellow-gold
)


@dataclass
class SimObject:
    """Simulated physical item anchored in belt coordinates."""

    obj_id: int
    b: float
    y: float
    len_m: float
    width_m: float
    color_bgr: tuple[int, int, int]
    group_id: int | None = None


def build_camera_homography(tilt_deg: float = 32.0, yaw_deg: float = 6.0) -> np.ndarray:
    """Compute exact 3x3 belt-plane (metres) -> camera-pixel homography."""
    cx, cy = FRAME_W * 0.5, FRAME_H * 0.5
    fx = fy = 1050.0
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    target = np.array([BELT_LEN_M * 0.5, BELT_WID_M * 0.5, 0.0], dtype=np.float64)
    tilt = math.radians(tilt_deg)
    yaw = math.radians(yaw_deg)
    dist = 1.65
    cam_pos = np.array(
        [
            target[0] - dist * math.sin(tilt) * math.sin(yaw),
            target[1] - dist * math.sin(tilt) * math.cos(yaw),
            dist * math.cos(tilt),
        ],
        dtype=np.float64,
    )

    fwd = target - cam_pos
    fwd /= np.linalg.norm(fwd)
    up_hint = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(fwd, up_hint)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd], axis=0)
    t = -R @ cam_pos
    M = K @ np.column_stack([R[:, 0], R[:, 1], t])
    return M / M[2, 2]


def _make_belt_texture(seed: int) -> np.ndarray:
    """Create seamless tileable rubber belt texture with high-frequency Sobel corners."""
    rng = np.random.default_rng(seed)
    base = np.full((RECT_H, RECT_W, 3), (56, 58, 62), dtype=np.float32)

    coarse = rng.normal(0.0, 10.0, (RECT_H // 4, RECT_W // 4)).astype(np.float32)
    coarse = cv2.resize(coarse, (RECT_W, RECT_H), interpolation=cv2.INTER_LINEAR)
    fine = rng.normal(0.0, 11.0, (RECT_H, RECT_W)).astype(np.float32)
    tex = coarse + fine
    for ch in range(3):
        base[:, :, ch] = np.clip(base[:, :, ch] + tex, 18, 120)

    # Periodic faint splice ribs + edge wear lines (low saturation, high gradient)
    for x in range(0, RECT_W, 240):
        cv2.line(base, (x, 0), (x, RECT_H - 1), (46, 48, 52), 2)
        cv2.line(base, (x + 2, 0), (x + 2, RECT_H - 1), (70, 72, 76), 1)
    for _ in range(180):
        rx = int(rng.integers(0, RECT_W))
        ry = int(rng.integers(12, RECT_H - 12))
        rad = int(rng.integers(2, 5))
        val = int(rng.integers(38, 86))
        cv2.circle(base, (rx, ry), rad, (val, val + 1, val + 2), -1)

    return base.astype(np.uint8)


def _make_floor_bg(seed: int) -> np.ndarray:
    """Create muted factory-floor background outside the belt."""
    rng = np.random.default_rng(seed + 999)
    bg = np.full((FRAME_H, FRAME_W, 3), (38, 40, 44), dtype=np.float32)
    grain = rng.normal(0.0, 4.0, (FRAME_H // 4, FRAME_W // 4)).astype(np.float32)
    grain = cv2.resize(grain, (FRAME_W, FRAME_H), interpolation=cv2.INTER_LINEAR)
    for ch in range(3):
        bg[:, :, ch] = np.clip(bg[:, :, ch] + grain, 15, 80)
    return bg.astype(np.uint8)


def _eval_speed(profile: str, t: float, duration_s: float, v_nom: float, cfg: dict[str, Any]) -> float:
    """Evaluate instantaneous belt velocity v_belt(t) in m/s."""
    if profile == "constant":
        return v_nom
    if profile == "ramp":
        u = t / max(duration_s, 1e-6)
        if u < 0.25:
            return v_nom
        if u < 0.45:
            alpha = (u - 0.25) / 0.20
            return v_nom * (1.0 - 0.70 * alpha)
        if u < 0.65:
            return 0.30 * v_nom
        if u < 0.85:
            alpha = (u - 0.65) / 0.20
            return v_nom * (0.30 + 0.70 * alpha)
        return v_nom
    if profile == "stop_start":
        for t0, t1 in cfg.get("_stops", []):
            if t0 <= t < t1:
                return 0.0
        return v_nom
    if profile == "reverse":
        rev_t0 = cfg.get("reverse_start_s", duration_s * 0.48)
        rev_dur = cfg.get("reverse_dur_s", 2.0)
        if rev_t0 <= t < rev_t0 + rev_dur:
            return -0.60 * v_nom
        return v_nom
    raise ValueError(f"Unknown speed_profile: {profile}")


def _build_stops(duration_s: float, rng: np.random.Generator, count: int = 10) -> list[tuple[float, float]]:
    """Build non-overlapping stop intervals (0.5–4.0 s) spread across the run."""
    stops: list[tuple[float, float]] = []
    usable_start = 6.0
    usable_end = max(usable_start + 5.0, duration_s - 6.0)
    span = (usable_end - usable_start) / max(count, 1)
    for i in range(count):
        dur = float(rng.uniform(0.5, min(4.0, max(0.6, span * 0.55))))
        t0 = usable_start + i * span + float(rng.uniform(0.1, max(0.2, span - dur - 0.2)))
        if t0 + dur < duration_s - 2.0:
            stops.append((round(t0, 3), round(t0 + dur, 3)))
    return stops


def _simulate_belt_timeline(
    duration_s: float,
    profile: str,
    v_nom: float,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate belt velocity on a 200 Hz grid for FPS-independent displacement S(t)."""
    n_steps = int(round(duration_s / SUBSTEP_DT)) + 1
    ts = np.arange(n_steps, dtype=np.float64) * SUBSTEP_DT
    vs = np.array([_eval_speed(profile, float(t), duration_s, v_nom, cfg) for t in ts], dtype=np.float64)
    ss = np.zeros_like(ts)
    if n_steps > 1:
        ss[1:] = np.cumsum(0.5 * (vs[:-1] + vs[1:]) * SUBSTEP_DT)
    return ts, vs, ss


def _spawn_objects(
    s_total: float,
    cfg: dict[str, Any],
    rng: np.random.Generator,
) -> list[SimObject]:
    """Spawn objects in belt coordinates covering the entire belt travel distance."""
    mode = cfg.get("spacing_mode", "regular")
    obj_len = float(cfg.get("obj_len_m", 0.10))
    obj_wid = float(cfg.get("obj_wid_m", 0.095))
    touch_prob = float(cfg.get("touch_prob", 0.30))

    objs: list[SimObject] = []
    b_cursor = -0.35
    b_end = max(s_total - 0.30, 1.5)
    next_id = 1
    group_id = 1

    while b_cursor > -b_end:
        if mode == "regular":
            step = float(cfg.get("spacing_m", 0.50))
            cluster_n = 1
        elif mode == "uneven":
            step = float(rng.uniform(cfg.get("spacing_min_m", 0.14), cfg.get("spacing_max_m", 0.85)))
            cluster_n = 1
        elif mode == "touching":
            step = float(rng.uniform(0.32, 0.72))
            cluster_n = int(rng.choice([2, 3], p=[0.7, 0.3])) if rng.random() < touch_prob else 1
        else:
            raise ValueError(f"Unknown spacing_mode: {mode}")

        y_center = BELT_WID_M * 0.5 + float(rng.uniform(-0.07, 0.07))
        col = PALETTE_BGR[int(rng.integers(0, len(PALETTE_BGR)))]
        cur_group = group_id if cluster_n > 1 else None
        if cluster_n > 1:
            group_id += 1

        for idx in range(cluster_n):
            b_pos = b_cursor - idx * obj_len
            objs.append(
                SimObject(
                    obj_id=next_id,
                    b=float(b_pos),
                    y=float(np.clip(y_center, 0.10, BELT_WID_M - 0.10)),
                    len_m=obj_len,
                    width_m=obj_wid,
                    color_bgr=col,
                    group_id=cur_group,
                )
            )
            next_id += 1

        b_cursor -= cluster_n * obj_len + step

    return objs


def _compute_crossings(
    objs: list[SimObject],
    ts: np.ndarray,
    vs: np.ndarray,
    ss: np.ndarray,
    t_max: float | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Compute exact ground-truth crossing times and net count at COUNT_LINE_X within [0, t_max]."""
    obj_crossings: list[dict[str, Any]] = []
    net_count = 0
    limit_t = float(ts[-1]) if t_max is None else float(t_max)
    for obj in objs:
        xs = obj.b + ss
        diff = xs - COUNT_LINE_X
        crosses: list[dict[str, Any]] = []
        for idx in range(1, len(ts)):
            if ts[idx - 1] > limit_t:
                break
            d0, d1 = float(diff[idx - 1]), float(diff[idx])
            if d0 < 0.0 <= d1:
                frac = -d0 / max(d1 - d0, 1e-12)
                t_cross = float(ts[idx - 1] + frac * SUBSTEP_DT)
                if t_cross <= limit_t + 1e-6:
                    v_cross = float(vs[idx - 1] + frac * (vs[idx] - vs[idx - 1]))
                    crosses.append({"t": round(t_cross, 4), "v_obj": round(v_cross, 4), "dir": 1})
                    net_count += 1
            elif d0 >= 0.0 > d1:
                frac = d0 / max(d0 - d1, 1e-12)
                t_cross = float(ts[idx - 1] + frac * SUBSTEP_DT)
                if t_cross <= limit_t + 1e-6:
                    v_cross = float(vs[idx - 1] + frac * (vs[idx] - vs[idx - 1]))
                    crosses.append({"t": round(t_cross, 4), "v_obj": round(v_cross, 4), "dir": -1})
                    net_count -= 1
        obj_crossings.append(
            {
                "id": obj.obj_id,
                "b": round(obj.b, 4),
                "len_m": obj.len_m,
                "width_m": obj.width_m,
                "crossings": crosses,
            }
        )
    return obj_crossings, net_count


def _luma_offset(cfg: dict[str, Any], t: float, rng: np.random.Generator) -> float:
    """Compute brightness offset for lighting stress scenario."""
    mode = cfg.get("light_mode", "none")
    if mode == "none":
        return 0.0
    amp = float(cfg.get("light_amp", 60.0))
    ramp = amp * math.sin(2.0 * math.pi * t / max(cfg.get("duration_s", 120.0) * 0.5, 1.0))
    flicker = float(rng.uniform(-18.0, 18.0)) if rng.random() < 0.15 else 0.0
    return ramp + flicker


def _build_dropout_mask(
    objs: list[SimObject],
    frame_times: np.ndarray,
    ts: np.ndarray,
    ss: np.ndarray,
    cfg: dict[str, Any],
    rng: np.random.Generator,
) -> dict[tuple[int, int], bool]:
    """Precompute per-(frame, obj_id) visibility drops for detector_dropout scenario."""
    if not cfg.get("dropout_enable", False):
        return {}
    drop_prob = float(cfg.get("dropout_prob", 0.25))
    blackout_frames = int(cfg.get("blackout_frames", 8))
    dropped: dict[tuple[int, int], bool] = {}

    # Trigger 8-frame line blackout windows on every 3rd crossing
    blackout_windows: list[tuple[int, int, int]] = []
    for k_obj, obj in enumerate(objs):
        if (k_obj % 3) != 1 and len(objs) > 2:
            continue
        xs = np.interp(frame_times, ts, obj.b + ss)
        near = np.where(np.abs(xs - COUNT_LINE_X) < 0.06)[0]
        if len(near) > 0:
            center = int(near[0])
            start = max(0, center - blackout_frames // 2)
            blackout_windows.append((obj.obj_id, start, start + blackout_frames))

    blackout_set = {
        (oid, f)
        for oid, s_f, e_f in blackout_windows
        for f in range(s_f, e_f)
    }

    for f_idx in range(len(frame_times)):
        for obj in objs:
            if (obj.obj_id, f_idx) in blackout_set or rng.random() < drop_prob:
                dropped[(f_idx, obj.obj_id)] = True
    return dropped


def _belt_pts_to_bbox(M_belt_to_img: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> list[int]:
    """Project belt-plane rectangle to clipped camera pixel bbox [x1, y1, x2, y2]."""
    pts = np.array([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]], dtype=np.float64)
    proj = cv2.perspectiveTransform(pts, M_belt_to_img)[0]
    bx1 = int(max(0, math.floor(float(proj[:, 0].min()))))
    by1 = int(max(0, math.floor(float(proj[:, 1].min()))))
    bx2 = int(min(FRAME_W - 1, math.ceil(float(proj[:, 0].max()))))
    by2 = int(min(FRAME_H - 1, math.ceil(float(proj[:, 1].max()))))
    return [bx1, by1, bx2, by2]


class _VideoSink:
    """Write BGR frames via ffmpeg H.264 CRF 28, with OpenCV fallback."""

    def __init__(self, out_path: Path, fps: float, crf: int = 28) -> None:
        self.out_path = out_path
        self._proc: subprocess.Popen[bytes] | None = None
        self._cv_writer: cv2.VideoWriter | None = None
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is not None:
            cmd = [
                ffmpeg_bin,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{FRAME_W}x{FRAME_H}",
                "-r",
                f"{fps:g}",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-crf",
                str(crf),
                "-preset",
                "veryfast",
                "-pix_fmt",
                "yuv420p",
                "-an",
                str(out_path),
            ]
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        else:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._cv_writer = cv2.VideoWriter(str(out_path), fourcc, fps, (FRAME_W, FRAME_H))

    def write(self, frame: np.ndarray) -> None:
        if self._proc is not None and self._proc.stdin is not None:
            self._proc.stdin.write(frame.tobytes())
        elif self._cv_writer is not None:
            self._cv_writer.write(frame)

    def close(self) -> None:
        if self._proc is not None:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
            rc = self._proc.wait()
            if rc != 0:
                raise RuntimeError(f"ffmpeg failed with exit code {rc}")
        if self._cv_writer is not None:
            self._cv_writer.release()


def _belt_state_label(v_now: float, v_nom: float) -> str:
    """Classify instantaneous ground-truth belt state."""
    if abs(v_now) < 0.05 * v_nom:
        return "STOPPED"
    if v_now < -0.10 * v_nom:
        return "REVERSED"
    if abs(v_now) < 0.60 * v_nom:
        return "SLOW"
    return "RUNNING"


def _render_frame(
    belt_tex: np.ndarray,
    floor_bg: np.ndarray,
    belt_mask_u8: np.ndarray,
    M_rect_to_img: np.ndarray,
    M_belt_to_img: np.ndarray,
    objs: list[SimObject],
    dropout_mask: dict[tuple[int, int], bool],
    f_idx: int,
    s_now: float,
    v_now: float,
    luma: float,
    pos_noise: np.ndarray,
    neg_noise: np.ndarray,
    rng: np.random.Generator,
    phantom_prob: float = 0.0,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Render one camera frame and return its ground-truth visible objects."""
    shift_px = (s_now * PX_PER_M) % RECT_W
    M_shift = np.array([[1.0, 0.0, shift_px], [0.0, 1.0, 0.0]], dtype=np.float32)
    rect_frame = cv2.warpAffine(
        belt_tex, M_shift, (RECT_W, RECT_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP
    )

    visible_objs: list[dict[str, Any]] = []
    for obj in objs:
        x_center = obj.b + s_now
        if x_center + obj.len_m * 0.5 < 0.0 or x_center - obj.len_m * 0.5 > BELT_LEN_M:
            continue
        is_dropped = dropout_mask.get((f_idx, obj.obj_id), False)
        x0, x1 = x_center - obj.len_m * 0.5, x_center + obj.len_m * 0.5
        y0, y1 = obj.y - obj.width_m * 0.5, obj.y + obj.width_m * 0.5
        visible_objs.append(
            {
                "id": obj.obj_id,
                "X": round(x_center, 4),
                "Y": round(obj.y, 4),
                "v_obj": round(v_now, 4),
                "bbox": _belt_pts_to_bbox(M_belt_to_img, x0, y0, x1, y1),
                "dropped": is_dropped,
            }
        )
        if not is_dropped:
            px0, py0 = max(0, int(round(x0 * PX_PER_M))), max(0, int(round(y0 * PX_PER_M)))
            px1, py1 = min(RECT_W - 1, int(round(x1 * PX_PER_M))), min(RECT_H - 1, int(round(y1 * PX_PER_M)))
            if px1 > px0 and py1 > py0:
                cv2.rectangle(rect_frame, (px0, py0), (px1, py1), obj.color_bgr, -1)
                seam = tuple(max(10, int(c * 0.72)) for c in obj.color_bgr)
                cv2.rectangle(rect_frame, (px0, py0), (px1, py1), seam, 2)

    if phantom_prob > 0.0 and rng.random() < phantom_prob:
        px_c = float(rng.uniform(COUNT_LINE_X - 0.35, COUNT_LINE_X + 0.35))
        py_c = float(rng.uniform(ROI_Y_MIN + 0.06, ROI_Y_MAX - 0.06))
        p_x0 = max(0, int(round((px_c - 0.045) * PX_PER_M)))
        p_x1 = min(RECT_W - 1, int(round((px_c + 0.045) * PX_PER_M)))
        p_y0 = max(0, int(round((py_c - 0.045) * PX_PER_M)))
        p_y1 = min(RECT_H - 1, int(round((py_c + 0.045) * PX_PER_M)))
        col = PALETTE_BGR[int(rng.integers(0, len(PALETTE_BGR)))]
        cv2.rectangle(rect_frame, (p_x0, p_y0), (p_x1, p_y1), col, -1)

    warped = cv2.warpPerspective(rect_frame, M_rect_to_img, (FRAME_W, FRAME_H))
    frame = floor_bg.copy()
    cv2.copyTo(warped, belt_mask_u8, frame)

    dy, dx = int(rng.integers(0, 64)), int(rng.integers(0, 64))
    cv2.add(frame, pos_noise[dy : dy + FRAME_H, dx : dx + FRAME_W], dst=frame)
    cv2.subtract(frame, neg_noise[dy : dy + FRAME_H, dx : dx + FRAME_W], dst=frame)
    luma_i = int(round(luma))
    if luma_i > 0:
        cv2.add(frame, (luma_i, luma_i, luma_i, 0), dst=frame)
    elif luma_i < 0:
        cv2.subtract(frame, (-luma_i, -luma_i, -luma_i, 0), dst=frame)
    return frame, visible_objs


def _build_gt_payload(
    scenario_name: str,
    cfg: dict[str, Any],
    fps: float,
    duration_s: float,
    seed: int,
    v_nom: float,
    true_count: int,
    objs: list[SimObject],
    obj_crossings: list[dict[str, Any]],
    frames_gt: list[dict[str, Any]],
    M_belt_to_img: np.ndarray,
    H_img_to_belt: np.ndarray,
) -> dict[str, Any]:
    """Assemble serializable ground-truth dictionary for a simulated run."""

    def _proj(pts: list[list[float]]) -> list[list[float]]:
        arr = np.array([pts], dtype=np.float64)
        out = cv2.perspectiveTransform(arr, M_belt_to_img)[0]
        return [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in out]

    a4_px = _proj([[0.20, 0.14], [0.20 + 0.297, 0.14], [0.20 + 0.297, 0.14 + 0.210], [0.20, 0.14 + 0.210]])
    roi_px = _proj([[ROI_X_MIN, ROI_Y_MIN], [ROI_X_MAX, ROI_Y_MIN], [ROI_X_MAX, ROI_Y_MAX], [ROI_X_MIN, ROI_Y_MAX]])
    line_px = _proj([[COUNT_LINE_X, ROI_Y_MIN], [COUNT_LINE_X, ROI_Y_MAX]])

    return {
        "scenario": scenario_name,
        "fps": fps,
        "duration_s": duration_s,
        "seed": seed,
        "width": FRAME_W,
        "height": FRAME_H,
        "true_count": true_count,
        "n_objects_spawned": len(objs),
        "stops": cfg.get("_stops", []),
        "calib": {
            "H": H_img_to_belt.tolist(),
            "M_belt_to_img": M_belt_to_img.tolist(),
            "a4_corners_px": a4_px,
            "roi_poly_px": roi_px,
            "count_line_px": line_px,
            "count_line_X": COUNT_LINE_X,
            "belt_axis_rad": 0.0,
            "L_nominal_m": float(cfg.get("obj_len_m", 0.10)),
            "W_obj_m": float(cfg.get("obj_wid_m", 0.095)),
            "v_nominal_mps": v_nom,
        },
        "objects": obj_crossings,
        "frames": frames_gt,
    }


def generate_scenario(
    scenario_name: str,
    scenario_cfg: dict[str, Any],
    out_dir: str | Path,
    fps: float = 25.0,
    duration_override: float | None = None,
) -> tuple[Path, Path]:
    """Generate MP4 video and ground-truth gt.json for a scenario."""
    cfg = dict(scenario_cfg)
    if duration_override is not None:
        cfg["duration_s"] = float(duration_override)

    duration_s = float(cfg.get("duration_s", 120.0))
    v_nom = float(cfg.get("v_nom", 0.36))
    profile = str(cfg.get("speed_profile", "constant"))
    seed = int(cfg.get("seed", 42))
    rng = np.random.default_rng(seed)

    if profile == "stop_start" and "_stops" not in cfg:
        stop_count = int(cfg.get("stop_count", max(1, round(10 * duration_s / 120.0))))
        cfg["_stops"] = _build_stops(duration_s, rng, count=stop_count)

    ts, vs, ss = _simulate_belt_timeline(duration_s, profile, v_nom, cfg)
    objs = _spawn_objects(float(np.max(ss)), cfg, rng)
    frame_times = np.arange(int(round(duration_s * fps)), dtype=np.float64) / fps
    t_max = float(frame_times[-1]) if len(frame_times) else duration_s
    obj_crossings, true_count = _compute_crossings(objs, ts, vs, ss, t_max=t_max)

    M_belt_to_img = build_camera_homography(
        tilt_deg=float(cfg.get("tilt_deg", 32.0)),
        yaw_deg=float(cfg.get("yaw_deg", 6.0)),
    )
    H_img_to_belt = np.linalg.inv(M_belt_to_img)
    H_img_to_belt /= H_img_to_belt[2, 2]
    M_rect_to_img = M_belt_to_img @ np.diag([1.0 / PX_PER_M, 1.0 / PX_PER_M, 1.0])

    belt_tex = _make_belt_texture(seed)
    floor_bg = _make_floor_bg(seed)
    raw_noise = rng.normal(0.0, float(cfg.get("noise_sigma", 3.0)), (FRAME_H + 64, FRAME_W + 64, 3))
    pos_noise = np.clip(np.rint(raw_noise), 0, 127).astype(np.uint8)
    neg_noise = np.clip(np.rint(-raw_noise), 0, 127).astype(np.uint8)
    belt_mask_u8 = cv2.warpPerspective(np.full((RECT_H, RECT_W), 255, dtype=np.uint8), M_rect_to_img, (FRAME_W, FRAME_H))

    dropout_mask = _build_dropout_mask(objs, frame_times, ts, ss, cfg, rng)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    stem = f"{scenario_name}_{int(round(fps))}fps"
    video_path, gt_path = out_path / f"{stem}.mp4", out_path / f"{stem}_gt.json"

    sink = _VideoSink(video_path, fps=fps, crf=int(cfg.get("crf", 28)))
    frames_gt: list[dict[str, Any]] = []
    try:
        for f_idx, t_now in enumerate(frame_times):
            s_now = float(np.interp(t_now, ts, ss))
            v_now = float(np.interp(t_now, ts, vs))
            luma = _luma_offset(cfg, float(t_now), rng)
            frame, visible_objs = _render_frame(
                belt_tex, floor_bg, belt_mask_u8, M_rect_to_img, M_belt_to_img,
                objs, dropout_mask, f_idx, s_now, v_now, luma, pos_noise, neg_noise, rng,
                phantom_prob=float(cfg.get("phantom_prob", 0.0)),
            )
            sink.write(frame)
            frames_gt.append({
                "frame": f_idx,
                "t": round(float(t_now), 4),
                "v_belt": round(v_now, 4),
                "S": round(s_now, 5),
                "state": _belt_state_label(v_now, v_nom),
                "luma_offset": round(luma, 2),
                "objects": visible_objs,
            })
    finally:
        sink.close()

    gt_payload = _build_gt_payload(
        scenario_name, cfg, fps, duration_s, seed, v_nom, true_count,
        objs, obj_crossings, frames_gt, M_belt_to_img, H_img_to_belt,
    )
    gt_path.write_text(json.dumps(gt_payload), encoding="utf-8")
    return video_path, gt_path


def load_scenarios(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Load simulator scenario definitions from sim/scenarios.yaml."""
    cfg_path = Path(path) if path is not None else Path(__file__).resolve().parent / "scenarios.yaml"
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    return dict(data.get("scenarios", {}))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sim.belt_sim")
    parser.add_argument("--scenario", default="regular", help="Scenario name or 'all'")
    parser.add_argument("--out", default="samples/sim/", help="Output directory")
    parser.add_argument("--fps", type=float, default=25.0, help="Frame rate (25, 10, or 5)")
    parser.add_argument("--duration", type=float, default=None, help="Override scenario duration (s)")
    parser.add_argument("--scenarios-file", default=None, help="Path to scenarios.yaml")
    args = parser.parse_args(argv)

    scenarios = load_scenarios(args.scenarios_file)
    targets = list(scenarios.keys()) if args.scenario == "all" else [args.scenario]
    for name in targets:
        if name not in scenarios:
            raise SystemExit(f"Unknown scenario '{name}'. Available: {', '.join(scenarios)}")
        v_path, g_path = generate_scenario(
            name,
            scenarios[name],
            args.out,
            fps=args.fps,
            duration_override=args.duration,
        )
        print(f"Generated {v_path} and {g_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
