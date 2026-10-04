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
6. ~~High-res (tiled) V-JEPA~~: tested, see below.

## Follow-up tests (same 249 segments, same scoring)

| Variant | Merged: geometry v2 F1 / recall / FA | On-track: geometry v2 F1 / recall / FA | Storm recall | Learned GB merged F1 |
|---|---|---|---|---|
| YOLO11n 960 px (baseline above) | **0.94 / 0.91 / 5%** | **0.80 / 0.72 / 4%** | 3/6 | 0.92 |
| YOLO11n + frames stabilised to the reference | 0.93 / 0.91 / 5% | 0.79 / 0.71 / 4% | 2/6 | 0.93 |
| YOLO11m 1280 px | 0.90 / 0.90 / 12% | 0.77 / 0.70 / 6% | 2/6 | 0.91 |
| YOLO11m 1280 px + stabilised | 0.90 / 0.90 / 12% | 0.77 / 0.70 / 6% | 2/6 | 0.92 |

High-res V-JEPA (2×2 tiles, 40×22 px patches): AUC 0.68 → 0.76 (on-track) and 0.73 → 0.77 (merged).
F1 is 0.64 / 0.72. Adding it to the learned model doesn't change anything.

- **Stabilisation: no gain.** Measured shake is at most ~10 px (median 0.3 px), and the ID-free
  stationary grouping (IoU ≥ 0.5) already tolerates that. About half the segments were warped, but no
  decision changed.
- **A larger detector is worse here.** YOLO11m finds ~20% more boxes, mostly distant or parked
  vehicles near the rail band. Recall stays the same and false alarms go from 5% to 12%.
- **The storm misses are geometry, not weather.** In `10th_DSCF0348` the stopped vehicles are detected
  and stationary. They stand at the far end of the crossing, where the zone transferred from the
  10th-day anchor ends, so their footprints measure 2–4 vehicle-heights away.

**The bottleneck is geometry, not perception.** Next: (a) rail band per recording from the
rail-segmentation model, or a per-recording check of the zone's far end; (b) ground contact from
instance masks (e.g. YOLO11-seg: lowest mask pixels) instead of the box's bottom quarter, which
over-reaches for tall vehicles seen obliquely; (c) "too close" in metres via a ground-plane homography.

Files: `detect_segments.py`, `vjepa_tiles.py`, `evaluate_policies.py`, `policy_results.txt`,
`policy_features.json`, `policy_features.png`.

## YOLO-only vs V-JEPA + YOLO on the full 3.8 h (`yolo_only_eval.py`)

YOLO-only = YOLO11n on every recording + the same geometry rule. Combined = the same alarms kept only
where the V-JEPA scan flagged a candidate. The 74 alarms only YOLO raised were reviewed
(`dataset/reviewer_labels_yolo_only_v1.json`): 15 on-track, 15 too close, 11 moving, 33 near without
a note (excluded). Scored over all known real events:

| Policy | System | Real events caught | Precision | False alarms / h |
|---|---|---|---|---|
| Merged | YOLO only | **158/169 (0.93)** | 0.88 | 5.3 |
| Merged | V-JEPA + YOLO | 142/169 (0.84) | **0.96** | **1.3** |
| On-track | YOLO only | **76/102 (0.75)** | 0.83 | 3.4 |
| On-track | V-JEPA + YOLO | 73/102 (0.72) | **0.89** | **1.9** |

**V-JEPA as a gate trades recall for precision.** It removes ~4 false alarms/h but loses 16 real
events, mostly too-close stops just outside the zone patches it watches. That makes the earlier
"V-JEPA flagged every stop" true only for the hand-picked original clips. For a safety alarm, run
YOLO + geometry on everything for vehicles. Keep V-JEPA (or the occupancy monitor) as a parallel
detector for things YOLO can't name (debris), not as a gate in front of YOLO.
