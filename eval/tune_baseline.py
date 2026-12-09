"""One-time ByteTrack hyperparameter grid tuning on regular & uneven @ 5 FPS (distinct seeds)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from baselines.bytetrack_line import ByteTrackLineBaseline
from beltcount.calib import BeltCalibration
from beltcount.detectors.hsv_cc import HsvCcDetector
from eval.metrics import compute_count_error
from sim.belt_sim import generate_scenario, load_scenarios

TUNING_SEEDS = {"regular": 201, "uneven": 202}


def _extract_dets(video_path: Path, gt: dict[str, Any], cal: BeltCalibration) -> list[tuple[float, list[Any]]]:
    det = HsvCcDetector(roi_mask=cal.roi_mask(int(gt["height"]), int(gt["width"])))
    cap = cv2.VideoCapture(str(video_path))
    seq: list[tuple[float, list[Any]]] = []
    idx = 0
    while True:
        ok, fr = cap.read()
        if not ok or idx >= len(gt["frames"]):
            break
        seq.append((float(gt["frames"][idx]["t"]), det.detect(fr)))
        idx += 1
    cap.release()
    return seq


def tune_bytetrack(duration_s: float = 60.0) -> dict[str, Any]:
    """Grid-search ByteTrack parameters on 5 FPS tuning clips and freeze best config."""
    scenarios = load_scenarios()
    cache_dir = Path("results/tmp/baseline_tune")
    cache_dir.mkdir(parents=True, exist_ok=True)

    datasets: list[tuple[str, dict[str, Any], BeltCalibration, list[tuple[float, list[Any]]]]] = []
    for name, seed in TUNING_SEEDS.items():
        sc = dict(scenarios[name])
        sc["seed"] = seed
        vp, gp = generate_scenario(name, sc, cache_dir, fps=5.0, duration_override=duration_s)
        gt = json.loads(gp.read_text(encoding="utf-8"))
        c = gt["calib"]
        cal = BeltCalibration(
            H=np.array(c["H"], dtype=np.float64),
            roi_poly_px=np.array(c["roi_poly_px"], dtype=np.float64),
            count_line_px=np.array(c["count_line_px"], dtype=np.float64),
            count_line_X=float(c["count_line_X"]),
        )
        datasets.append((name, gt, cal, _extract_dets(vp, gt, cal)))

    grid_rows: list[dict[str, Any]] = []
    for track_buffer in (10, 25, 45):
        for match_thresh in (0.80, 0.90, 0.97, 0.995):
            for track_high_thresh in (0.35, 0.50):
                errs_pct = []
                counts = {}
                for name, gt, cal, seq in datasets:
                    bt = ByteTrackLineBaseline(
                        cal,
                        fps=5.0,
                        track_high_thresh=track_high_thresh,
                        track_low_thresh=0.05,
                        new_track_thresh=track_high_thresh,
                        track_buffer=track_buffer,
                        match_thresh=match_thresh,
                        fuse_score=False,
                    )
                    cnt = 0
                    for t_now, dets in seq:
                        cnt, _, _ = bt.step(t_now, dets)
                    _, ep = compute_count_error(cnt, int(gt["true_count"]))
                    errs_pct.append(ep)
                    counts[name] = (cnt, int(gt["true_count"]))
                grid_rows.append(
                    {
                        "track_buffer": track_buffer,
                        "match_thresh": match_thresh,
                        "track_high_thresh": track_high_thresh,
                        "mean_err_pct": round(float(np.mean(errs_pct)), 2),
                        "reg_pred": counts["regular"][0],
                        "reg_gt": counts["regular"][1],
                        "un_pred": counts["uneven"][0],
                        "un_gt": counts["uneven"][1],
                    }
                )

    grid_rows.sort(key=lambda r: (r["mean_err_pct"], r["track_buffer"]))
    best = grid_rows[0]
    frozen = {
        "track_high_thresh": best["track_high_thresh"],
        "track_low_thresh": 0.05,
        "new_track_thresh": best["track_high_thresh"],
        "track_buffer": best["track_buffer"],
        "match_thresh": best["match_thresh"],
        "fuse_score": False,
    }
    Path("configs/baseline_tuned.yaml").write_text(yaml.safe_dump(frozen, sort_keys=False), encoding="utf-8")

    lines = [
        "# Baseline A Tuning (`results/baseline_tuning.md`)",
        "",
        f"- **Tuning clips**: `regular` (seed `201`), `uneven` (seed `202`) @ `5 FPS`, `{duration_s:.0f} s` (disjoint from eval seeds `101..108`).",
        f"- **Frozen `A-tuned` params** (`configs/baseline_tuned.yaml`): `track_buffer={frozen['track_buffer']}`, "
        f"`match_thresh={frozen['match_thresh']}`, `track_high_thresh={frozen['track_high_thresh']}`, `fuse_score=False`.",
        "",
        "| track_buffer | match_thresh | track_high_thresh | regular (pred/GT) | uneven (pred/GT) | Mean Err (%) |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for r in grid_rows:
        lines.append(
            f"| {r['track_buffer']} | {r['match_thresh']:.3f} | {r['track_high_thresh']:.2f} | "
            f"{r['reg_pred']}/{r['reg_gt']} | {r['un_pred']}/{r['un_gt']} | {r['mean_err_pct']:.2f}% |"
        )
    Path("results/baseline_tuning.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Best A-tuned: {frozen} (mean_err={best['mean_err_pct']:.2f}%)")
    return frozen


if __name__ == "__main__":
    tune_bytetrack()
