"""Plotting utilities for evaluation benchmarks (150 DPI PNGs with titles and units)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Sequence

_mpl_dir = Path("results/tmp/matplotlib").resolve()
_mpl_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_dir))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_fps_robustness(
    summary_rows: Sequence[dict[str, Any]],
    out_path: str | Path,
) -> Path:
    """Plot mean count error (%) vs input FPS {25, 15, 10, 5} for Baseline A vs Ours B."""
    fps_vals = sorted({int(r["fps"]) for r in summary_rows}, reverse=True)
    mean_a = [
        float(np.mean([r["err_pct_a"] for r in summary_rows if int(r["fps"]) == f]))
        for f in fps_vals
    ]
    mean_b = [
        float(np.mean([r["err_pct_b"] for r in summary_rows if int(r["fps"]) == f]))
        for f in fps_vals
    ]
    max_a = [
        float(np.max([r["err_pct_a"] for r in summary_rows if int(r["fps"]) == f]))
        for f in fps_vals
    ]
    max_b = [
        float(np.max([r["err_pct_b"] for r in summary_rows if int(r["fps"]) == f]))
        for f in fps_vals
    ]

    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=150)
    x = np.arange(len(fps_vals))
    ax.plot(x, mean_a, "o--", color="#d95f02", linewidth=2.2, markersize=7, label="Baseline A (ByteTrack + pixel line) — mean")
    ax.plot(x, mean_b, "s-", color="#1b9e77", linewidth=2.4, markersize=7, label="Ours B (Belt-Frame Ledger + Flux) — mean")
    ax.fill_between(x, mean_a, max_a, color="#d95f02", alpha=0.14, label="Baseline A max bound")
    ax.fill_between(x, mean_b, max_b, color="#1b9e77", alpha=0.14, label="Ours B max bound")

    for xi, ya, yb in zip(x, mean_a, mean_b):
        ax.annotate(f"{ya:.1f}%", (xi, ya), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, color="#a04000")
        ax.annotate(f"{yb:.1f}%", (xi, yb), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8, color="#11664d")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{f} FPS" for f in fps_vals])
    ax.set_xlabel("Input Video Frame Rate (FPS)")
    ax.set_ylabel("Mean Count Error (%)")
    ax.set_title("FPS Robustness: Count Error vs Frame Rate (8 Scenarios)")
    ax.set_ylim(bottom=-1.0)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_compute_pareto(
    pareto_rows: Sequence[dict[str, Any]],
    out_path: str | Path,
) -> Path:
    """Plot Count Error (%) vs amortized CPU ms/frame across detector stride {1,2,3,5}."""
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=150)

    for backend_label, key, color, marker in (
        ("YOLO26n (imgsz=640) + Ledger", "ms_yolo640", "#386cb0", "o"),
        ("YOLO26n (imgsz=480) + Ledger", "ms_yolo480", "#7570b3", "^"),
        ("HSV+CC + Ledger", "ms_hsv", "#1b9e77", "s"),
    ):
        xs = [float(r[key]) for r in pareto_rows if key in r]
        ys = [float(r["mean_err_pct"]) for r in pareto_rows if key in r]
        strides = [int(r["stride"]) for r in pareto_rows if key in r]
        if not xs:
            continue
        ax.plot(xs, ys, marker=marker, linestyle="-", color=color, linewidth=2.0, markersize=7, label=backend_label)
        for xv, yv, st in zip(xs, ys, strides):
            ax.annotate(f"s={st}", (xv, yv), textcoords="offset points", xytext=(5, 6), fontsize=8, color=color)

    ax.axvline(66.7, color="#999999", linestyle="--", linewidth=1.2, label="15 FPS real-time budget (66.7 ms)")
    ax.set_xlabel("Amortized CPU Compute Time (ms / frame)")
    ax.set_ylabel("Mean Count Error Across Stress Subset (%)")
    ax.set_title("Accuracy vs CPU Compute Pareto (Detector Stride 1, 2, 3, 5)")
    ax.set_ylim(bottom=-0.5)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
