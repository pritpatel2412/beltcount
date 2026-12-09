"""Configuration loading, dataclass definitions, and logging setup."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, TypeVar

import yaml

T = TypeVar("T")


@dataclass
class CalibConfig:
    """Homography, belt ROI, count line, and physical reference dimensions."""

    a4_length_m: float = 0.297
    a4_width_m: float = 0.210
    H: list[list[float]] | None = None
    roi_poly: list[list[float]] = field(default_factory=list)
    count_line_px: list[list[float]] = field(default_factory=list)
    count_line_X: float = 0.50
    belt_axis_rad: float = 0.0
    fps_hint: float = 25.0
    v_nominal_mps: float | None = None
    L_nominal_m: float | None = None
    W_obj_m: float = 0.12


@dataclass
class PreprocessConfig:
    """Frame preprocessing options."""

    max_width: int = 1280
    max_height: int = 720
    use_clahe: bool = False


@dataclass
class MotionConfig:
    """Belt optical-flow odometer and lighting monitor settings."""

    max_features: int = 300
    min_features: int = 60
    fb_thresh_px: float = 1.0
    mad_thresh: float = 3.0
    ema_alpha: float = 0.4
    median_window: int = 5
    luma_delta_thresh: float = 25.0
    luma_window_s: float = 1.0
    light_freeze_s: float = 1.0
    decay_tau_s: float = 1.0


@dataclass
class StateConfig:
    """Belt state machine hysteresis thresholds."""

    warmup_s: float = 5.0
    stopped_enter_ratio: float = 0.05
    stopped_enter_s: float = 0.4
    stopped_exit_ratio: float = 0.15
    stopped_exit_s: float = 0.2
    slow_ratio: float = 0.60
    reversed_enter_ratio: float = 0.10
    reversed_enter_s: float = 0.3
    min_conf: float = 0.15


@dataclass
class DetectorConfig:
    """Object detector backend configuration."""

    backend: str = "hsv_cc"
    model_path: str = "weights/yolo26n.onnx"
    imgsz: int = 640
    conf_thresh: float = 0.35
    classes: list[int] = field(default_factory=list)
    det_stride: int = 1
    min_area_px: int = 200
    hsv_lower: list[int] = field(default_factory=lambda: [0, 70, 50])
    hsv_upper: list[int] = field(default_factory=lambda: [180, 255, 255])


@dataclass
class LedgerConfig:
    """Belt-frame association, counting, speed regression, and slip thresholds."""

    sigma_b_ratio: float = 0.35
    lambda_iou: float = 0.5
    mu_cls: float = 1.0
    gate_b_min_m: float = 0.03
    gate_b_ratio: float = 0.5
    gate_y_ratio: float = 0.5
    tau_new: float = 0.35
    confirm_hits: int = 3
    confirm_hits_stride: int = 2
    ghost_s: float = 0.85
    exit_margin_m: float = 0.05
    net_count: bool = True
    speed_window_s: float = 0.5
    speed_min_samples: int = 4
    slip_ratio: float = 0.15
    slip_dur_s: float = 0.5
    split_ratio: float = 1.5


@dataclass
class FluxConfig:
    """Touching-object splitter and independent flux counter settings."""

    line_band_m: float = 0.04
    enable_splitter: bool = True
    enable_flux: bool = True


@dataclass
class OutputConfig:
    """Pipeline output destinations."""

    out_dir: str = "out"
    save_video: bool = True
    headless: bool = False


@dataclass
class AppConfig:
    """Top-level beltcount application configuration."""

    calib: CalibConfig = field(default_factory=CalibConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    motion: MotionConfig = field(default_factory=MotionConfig)
    state: StateConfig = field(default_factory=StateConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    ledger: LedgerConfig = field(default_factory=LedgerConfig)
    flux: FluxConfig = field(default_factory=FluxConfig)
    output: OutputConfig = field(default_factory=OutputConfig)


def _merge_dataclass(cls: type[T], data: dict[str, Any] | None) -> T:
    """Recursively populate a dataclass instance from a partial dict."""
    if not data:
        return cls()
    valid = {f.name: f for f in fields(cls)}
    kwargs: dict[str, Any] = {}
    for key, val in data.items():
        if key not in valid:
            raise ValueError(f"Unknown config key '{key}' in {cls.__name__}")
        cur = getattr(cls(), key)
        if is_dataclass(cur) and isinstance(val, dict):
            kwargs[key] = _merge_dataclass(type(cur), val)
        else:
            kwargs[key] = val
    return cls(**kwargs)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Merge override dictionary onto base dictionary without mutating inputs."""
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def load_config(
    path: str | Path | None = None,
    default_path: str | Path | None = None,
) -> AppConfig:
    """Load YAML configuration, merging over configs/default.yaml when available."""
    base_data: dict[str, Any] = {}
    if default_path is None:
        candidate = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"
        if candidate.exists():
            default_path = candidate
    if default_path is not None and Path(default_path).exists():
        base_data = yaml.safe_load(Path(default_path).read_text(encoding="utf-8")) or {}

    if path is not None:
        override = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        base_data = _deep_merge(base_data, override)

    return _merge_dataclass(AppConfig, base_data)


def save_config(cfg: AppConfig, path: str | Path) -> None:
    """Persist AppConfig to YAML."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(asdict(cfg), sort_keys=False), encoding="utf-8")


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure root beltcount logger."""
    numeric = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger("beltcount")
