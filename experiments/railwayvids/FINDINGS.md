# railwayvids: V-JEPA 2 vs. occupancy monitor (2026-10-01)

## Data
- 2 sites (10th, bicentennial), fixed elevated cameras, 1280×720, 25 or 30 fps.
- 30 `ontracks` clips: a vehicle comes to a complete stop on the tracks for more than 3 s.
- 16 unique `normal` clips. `bicentennial/normal/clip7–10` are byte-identical copies of `10th/normal/clip7–10` and were dropped.
- 23 unedited 10-min recordings (3.8 h): 14 day, 3 dusk (one rainy), 6 night (IR).
- Every short clip is cut from one of the recordings (`clip_sources.json`). Each method uses that recording as the camera's "normal":
  - median background image for the occupancy monitor;
  - per-patch median V-JEPA tokens over 40 windows for V-JEPA.
- Danger zones were hand-drawn for 4 camera setups and transferred to each recording by ORB+RANSAC (`make_zones.py`).

## Methods compared (clip level: is there a stop on the tracks in this clip?)

| Method | Training | AUC (95% CI) | AUC 10th / bic | Threshold set on one site, applied to the other (bal. acc) |
|---|---|---|---|---|
| **V-JEPA persist**: max over zone patches of the distance to the camera reference that holds for 3 consecutive 1 s windows | none | **0.99 (0.97–1.00)** | 1.00 / 1.00 | 0.87 (10th→bic), 0.95 (bic→10th) |
| V-JEPA any: max distance, no persistence | none | 0.91 (0.82–0.98) | 0.97 / 0.82 | 0.73, 0.93 |
| pixels persist: same logic on raw colour difference | none | 0.89 (0.78–0.97) | 0.89 / 0.97 | 0.75, 0.68 |
| occupancy monitor, no detector (alarm at 3 s) | none | 0.76 (0.54–0.93) | 0.73 / 0.80 | recall 23/30, false alarms 4/16 |
| occupancy monitor + YOLO11n (after the footprint fix) | none | 0.82 (0.66–0.96) | 0.86 / 0.76 | recall 26/30, false alarms 6/16 |

Supervised linear probe on frozen V-JEPA zone features (camera-normalised): AUC 0.90 (10th→bic),
0.88 (bic→10th), 1.00 leave-one-recording-out. The unsupervised persistence score does as well
without any training.

## What it means
- **V-JEPA features with each camera's own reference plus a 3 s persistence rule separate stopped
  vehicles from normal traffic almost perfectly on this set, with no training.**
- The persistence logic and the camera reference do much of the work: on raw pixels they reach 0.89.
  V-JEPA features add robustness to night IR, headlights, glare and colour casts, raising it to 0.99.
- The occupancy monitor's weaknesses on this data, from rendered failure cases:
  - stability gate too strict at night (headlight flicker and IR noise reset dwell);
  - colour-cast and low-sun changes against a single 10-min median reference;
  - the car stops at the far tip of the hand-drawn zone;
  - **bug, fixed:** the detector's foot-point test treated cars parked across a thin oblique zone as
    "in front of the zone". It now uses the box's bottom-quarter footprint, and bicentennial recall
    went from 7/15 to 11/15.

## Caveats
- 46 clips, hand-selected and clean. Real streams contain borderline cases: creeping queues, and
  stops just before the rails.
- Clip classification is easier than continuous monitoring. Alarm timing and false alarms per hour
  on the 3.8 h of recordings are not measured yet.
- V-JEPA patches here are 80×45 source px (16×16 grid), so small-debris sensitivity is untested.
- No trains or gates in this data.
- Speed: V-JEPA 2 ViT-L takes ~0.3 s per 2 s window on the M4 Pro GPU. One window per second is
  real time; edge hardware is not tested.

## Files
- `match_clips.py`, `make_refs.py`, `make_zones.py`: data preparation.
- `vjepa_extract.py`, `vjepa_eval.py`: V-JEPA features and scoring. Results are in `vjepa_eval_results.txt` and `vjepa_eval_scores.png`.
- `occupancy_eval.py`: occupancy-monitor scoring. Results are in `occupancy_nodet.json` and `occupancy_det.json`.
