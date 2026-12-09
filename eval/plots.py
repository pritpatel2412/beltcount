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
    """Plot mean count error (%) vs input FPS {25, 15, 10, 5} for A-default, A-tuned, and Ours B."""
    fps_vals = sorted({int(r["fps"]) for r in summary_rows}, reverse=True)
    n_scenarios = len({r["scenario"] for r in summary_rows})

    def _agg(key: str) -> list[float]:
        return [float(np.mean([r[key] for r in summary_rows if int(r["fps"]) == f])) for f in fps_vals]

    mean_ad = _agg("err_pct_a_def")
    mean_at = _agg("err_pct_a_tuned")
    mean_b = _agg("err_pct_b")

    fig, ax = plt.subplots(figsize=(7.8, 4.7), dpi=150)
    x = np.arange(len(fps_vals))
    ax.plot(x, mean_ad, "o:", color="#d95f02", linewidth=2.0, markersize=6, label="Baseline A-default (ByteTrack)")
    ax.plot(x, mean_at, "^--", color="#7570b3", linewidth=2.2, markersize=6.5, label="Baseline A-tuned (5 FPS grid)")
    ax.plot(x, mean_b, "s-", color="#1b9e77", linewidth=2.4, markersize=7, label="Ours B (Belt-Frame Ledger + Flux)")

    for xi, yad, yat, yb in zip(x, mean_ad, mean_at, mean_b):
        ax.annotate(f"{yad:.1f}%", (xi, yad), textcoords="offset points", xytext=(-10, 7), ha="center", fontsize=8, color="#a04000")
        ax.annotate(f"{yat:.1f}%", (xi, yat), textcoords="offset points", xytext=(14, 7), ha="center", fontsize=8, color="#4e4988")
        ax.annotate(f"{yb:.1f}%", (xi, yb), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color="#11664d")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{f} FPS" for f in fps_vals])
    ax.set_xlabel("Input Video Frame Rate (FPS)")
    ax.set_ylabel("Mean Count Error (%)")
    ax.set_title(f"FPS Robustness: Count Error vs Frame Rate ({n_scenarios} Sim Scenarios; Detections: HSV)")
    ax.set_ylim(0.0, max(max(mean_ad + mean_at + mean_b) * 1.15, 12.0))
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
    """Plot Count Error (%) vs CPU ms/frame across detector stride {1,2,3,5} for HSV sim."""
    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=150)

    xs = [float(r["ms_hsv"]) for r in pareto_rows]
    ys = [float(r["mean_err_pct"]) for r in pareto_rows]
    strides = [int(r["stride"]) for r in pareto_rows]
    ax.plot(xs, ys, marker="s", linestyle="-", color="#1b9e77", linewidth=2.2, markersize=7, label="HSV+CC + Belt-Frame Ledger")
    for idx_pt, (xv, yv, st) in enumerate(zip(xs, ys, strides)):
        y_off = 6 + (14 * (idx_pt % 3) if yv < 0.1 else 0)
        ax.annotate(f"stride={st}", (xv, yv), textcoords="offset points", xytext=(6, y_off), fontsize=8.5, color="#11664d")

    ax.axvline(66.7, color="#666666", linestyle="--", linewidth=1.2)
    y_top = max(max(ys) * 1.25, 2.0)
    ax.text(65.5, y_top * 0.92, "15 FPS budget (66.7 ms)", rotation=90, va="top", ha="right", fontsize=8, color="#555555")
    ax.set_xlabel("Amortized CPU Compute Time (ms / frame)")
    ax.set_ylabel("Mean Count Error Across Stress Subset (%)")
    ax.set_title("Accuracy vs CPU Compute — Sim\naccuracy: HSV detections (sim); latency: measured per backend", fontsize=10.5)
    ax.set_ylim(0.0, y_top)
    ax.set_xlim(left=0.0, right=max(max(xs) + 10.0, 72.0))
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_summary_table(
    main_rows: Sequence[dict[str, Any]],
    timing: dict[str, dict[str, float]],
    out_path: str | Path,
) -> Path:
    """Render a crisp 5-headline summary table PNG pulled strictly from main_rows & timing."""
    n_sc = len({r["scenario"] for r in main_rows})

    def _mean(fps: int, key: str) -> str:
        vals = [float(r[key]) for r in main_rows if int(r["fps"]) == fps and r.get(key) is not None]
        return "N/A" if not vals else f"{np.mean(vals):.2f}%"

    bmape_b = [float(r["bmape_b"]) for r in main_rows if int(r["fps"]) >= 10 and r.get("bmape_b") is not None]
    bmape_at = [float(r["bmape_a_tuned"]) for r in main_rows if int(r["fps"]) >= 10 and r.get("bmape_a_tuned") is not None]

    base_ms = (
        float(timing.get("motion", {}).get("median", 0.0))
        + float(timing.get("state", {}).get("median", 0.0))
        + float(timing.get("ledger", {}).get("median", 0.0))
    )
    hsv_ms = base_ms + float(timing.get("detect_hsv_cc", {}).get("median", 0.0))
    y480_ms = base_ms + float(timing.get("detect_yolo26n_480", {}).get("median", 0.0))

    table_rows = [
        ["Mean Count Err @ 25 FPS", _mean(25, "err_pct_b"), _mean(25, "err_pct_a_tuned"), _mean(25, "err_pct_a_def")],
        ["Mean Count Err @ 10 FPS", _mean(10, "err_pct_b"), _mean(10, "err_pct_a_tuned"), _mean(10, "err_pct_a_def")],
        ["Mean Count Err @ 5 FPS", _mean(5, "err_pct_b"), _mean(5, "err_pct_a_tuned"), _mean(5, "err_pct_a_def")],
        [
            "Belt Speed MAPE (>=10 FPS)",
            f"{np.mean(bmape_b):.2f}%" if bmape_b else "N/A",
            f"{np.mean(bmape_at):.2f}%" if bmape_at else "N/A",
            "—",
        ],
        [
            "CPU Stage Latency (720p)",
            f"{hsv_ms:.1f} ms (HSV) / {y480_ms:.1f} ms (Y480)",
            "—",
            "—",
        ],
    ]
    col_labels = ["Headline Metric", "Ours B (Ledger + Flux)", "Baseline A-tuned", "Baseline A-default"]

    fig, ax = plt.subplots(figsize=(9.2, 3.2), dpi=150)
    ax.axis("off")
    ax.set_title(
        f"beltcount Headline Summary ({n_sc} Sim Scenarios; Detections: HSV+CC; Timing: CPU 720p)",
        fontsize=10.5, fontweight="bold", pad=10,
    )
    tbl = ax.table(
        cellText=table_rows,
        colLabels=col_labels,
        cellLoc="center",
        loc="center",
        colWidths=[0.30, 0.30, 0.20, 0.20],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    tbl.scale(1.0, 1.55)
    for (r_idx, c_idx), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cfd8dc")
        if r_idx == 0:
            cell.set_facecolor("#263238")
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor("#f7faf9" if r_idx % 2 == 1 else "#ffffff")
            if c_idx == 1:
                cell.set_text_props(weight="bold", color="#0f5132")
    fig.tight_layout()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
