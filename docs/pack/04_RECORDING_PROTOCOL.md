# 04 — Recording Protocol (you do this; shoot by Thu 10 Dec)

## A. Pick a moving surface (best → fallback)
1. **Treadmill** (best): display gives ground-truth belt speed. Run at low speed (2–4 km/h). Keep fingers clear; place/remove objects from the side with the belt moving slowly.
2. **Pulled cloth / paper roll / rubber mat** on a smooth table: mark 10 cm ticks along the edge, pull steadily with string. Ground truth from tick-passing times.
3. **Rolling bed of a toy/motor conveyor** if you have one.
Surface needs *some* texture (print a noise/checker pattern, tape marks, stickers). A plain featureless belt forces fallbacks and hurts demo quality.

## B. Objects
Distinct from belt colour. Use ~12–20 of: bottle caps, small boxes, cups, oranges, Rubik's cube, marker pens. Mix 2 sizes. COCO-friendly (bottle, cup, orange, apple) = zero-training detector; coloured boxes also fine (HSV backend).

## C. Camera (CCTV-like, per form)
- Phone on tripod/shelf, **1080p max, not 4K**, 25–30 fps (we downsample later to 10 fps / 720p).
- High and **slightly off-angle** (30–40° from vertical, not dead-top-down, not side-on). Fixed. No digital zoom. Lock exposure/focus if phone allows.
- Whole visible belt segment ≥ 1 m long, count line near the middle.
- Put an **A4 sheet flat on the belt** for 3 s at the start of each clip (calibration target), then remove.
- Place a printed sign or paper with the clip ID in view for 1 s at start.

## D. Shot list (clip 1 = TUNE, clip 2 = TEST; 2–3 min each, different object arrangement)
Perform in this order, speak nothing, keep a notebook:
1. 0:00 A4 sheet on belt (3 s), remove. Belt running, empty, 10 s.
2. Objects spaced evenly, ~10 objects.
3. Uneven spacing incl. two close but not touching.
4. **Touching** pairs and a triple (push objects together before they enter).
5. Slow belt to ~40%, then back to normal.
6. **Stop** the belt 2–3× (1–3 s each) with objects under the count line; restart.
7. **Light change**: turn a room light off/on or dim once, plus one phone-torch flash.
8. A hand enters the belt area once (to remove an object) to test robustness.
9. Optional: reverse motion 2 s (only if safe).
Clip 2 repeat with fresh arrangement; no tuning on it afterwards.

## E. Ground truth (do while filming or from replay)
1. **Count**: notebook tally per segment; final total. Then run `tools/annotate_counts.py clip.mp4`: replay, press SPACE each time an object crosses the line → `gt_counts.csv` (timestamps).
2. **Belt speed**: treadmill display value(s) per segment, or time a tick mark over a measured distance with the video itself (frame stamps). Write each segment's speed in `gt_belt.csv` (`t_start,t_end,v_mps`).
3. **Object speed**: for 3–5 objects, measure a known distance (e.g., 0.5 m ruler taped alongside) and time it from video frames → `gt_obj.csv`.
4. Record **belt length/width or A4** dims used for calibration.

## F. Make the CCTV-style demo clip
```
ffmpeg -i raw.mp4 -vf "scale=1280:-2,fps=10" -c:v libx264 -crf 28 -preset veryfast -an cctv_720p10.mp4
```
Also keep 25 fps version for the 25/10/5 comparison. Final submitted demo video = annotated run output (HUD) **plus** a 15 s picture-in-picture or side-by-side of the raw CCTV clip so reviewers see the real input.

## G. Files to deliver to Antigravity
`samples/real/clip1_tune.mp4`, `clip2_test.mp4`, GT CSVs, calibration dims, short notes (object type, belt type, camera angle).

## H. Checks before leaving the setup
- Re-watch both clips: A4 visible at start, whole belt sharp, no blown highlights, objects always inside frame.
- Can you tell by eye when each object crosses the line? If not, move the camera.
