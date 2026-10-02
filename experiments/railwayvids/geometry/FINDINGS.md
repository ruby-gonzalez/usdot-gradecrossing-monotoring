# Alarm policies: "on the tracks" vs "on the tracks or too close" (2026-10-02)

Data: `railway_crossing_stops_v1`, 249 scored segments (87 on-track, 52 too-close, 110 safe) from 23
recordings at 2 sites. `near_unspecified` (26) and `unsure` (6) are excluded. "Too close" =
`near_foul_zone` and `near_exit_side`; "safe" = waiting behind the stop line, moving traffic, or the
cross road. Learned models are always tested on recordings, or a whole site, they were not trained on.

## Results

| Method | **Three-level: ALARM = on track** (F1 / recall / FA rate) | **Merged: on track OR too close** (F1 / recall / FA rate / AUC) |
|---|---|---|
| V-JEPA persistence score (scan) | 0.51 / 0.60 / 40% | 0.66 / 0.60 / 29% / 0.73 |
| How long the scan flagged it | 0.63 / 0.82 / 41% | 0.75 / 0.75 / 31% / 0.81 |
| Geometry v1 (tracker IDs, close ≤ 0.5 box-heights) | 0.74 / 0.64 / 5% | 0.88 / 0.79 / 2% / 0.91 |
| **Geometry v2** (no track IDs, close ≤ 0.5) | 0.80 / 0.72 / 4% | 0.92 / 0.88 / 3% / 0.94 |
| **Geometry v2, "close" threshold tuned on the other site** (both chose 0.75) | — | **0.94 / 0.91 / 5% / 0.96** |
| Gradient boosting, unseen recording | **0.87 / 0.89 / 8%** | 0.92 / 0.91 / 8% / 0.95 |
| Gradient boosting, unseen site | 0.87 / 0.94 / 12% | 0.92 / 0.91 / 8% / 0.95 |

Three classes (safe / too close / on track): macro-F1 0.73 for the rule, 0.75 learned. Most errors
are on-track vs too-close confusions at the boundary, where partial overlaps sit.

**End to end on 3.8 h** (V-JEPA scan as candidate generator, then geometry v2):

| Policy | Alarms | False alarms | Catches |
|---|---|---|---|
| Merged | 26.5 / h | **0.8 / h** | 97/109 |
| On-track only | 11.9 / h | 1.9 / h (mostly too-close stops) | 38/57 |

## What makes the difference

1. **Merging on-track and too-close** removes the hardest boundary. Merged F1 is 0.88–0.94, against
   0.74–0.87 for on-track only.
2. **Where the vehicle stands matters more than how different the scene looks.** The detector box's
   bottom-quarter footprint against the rail band, plus the gap in vehicle heights, carries almost
   all of the signal (permutation importance: `geo2_min_dist` 0.37, every V-JEPA feature ≤ 0.01).
   V-JEPA persistence is still the best candidate generator: it flagged every known stop.
3. **Stationarity without tracker IDs** (a box keeps re-appearing in the same place, IoU ≥ 0.5) fixes
   stop timers broken by ID switches. Merged recall 0.79 → 0.88.
4. **The "too close" distance**, tuned on one site and tested on the other, is 0.75 vehicle-heights at
   both sites.

## Remaining errors (geometry v2, merged): 12 misses, 5 false alarms
- **Severe weather and shaking camera** (`10th_DSCF0348`): 3/6 caught. Detector boxes jitter and
  fragment.
- Stops that end inside the segment, large or turning vehicles, partly visible vehicles.
- False alarms: 2 original "normal" clips, a ~2 s stop past the stop line (c218, borderline by the
  reviewer's own note), and 2 others.

## Ideas not tried yet, roughly by expected value
1. **Stabilise frames before detection** (the monitor's reference-anchored aligner) and smooth boxes
   over time. Targets the weather and shake misses.
2. **A larger detector** (YOLO11s/m at 1280 px) for night, rain and partial views. It's slower, so run it
   only on candidate segments flagged by the scan (two-stage design).
3. **Rail-band geometry from the rail-segmentation model** instead of hand-drawn polygons, plus a
   ground-plane homography (from lane markings) so "too close" is in metres, not box heights.
4. **Severity output**: one alarm for merged positives, labelled on-track vs too-close (3-class model)
   so operators can prioritise. The busy intersections produce ~26 merged alarms per hour, so alert
   policy matters.
5. More labels: confirm the 26 `near_unspecified` segments and the note-derived sub-labels; add a
   third site to test generalisation properly.
6. High-res (tiled) V-JEPA: still extracting at the time of writing. It's unlikely to matter given
   the importances above.

Files: `detect_segments.py`, `vjepa_tiles.py`, `evaluate_policies.py`, `policy_results.txt`,
`policy_features.json`, `policy_features.png`.
