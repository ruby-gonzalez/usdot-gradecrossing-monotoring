# E13: Gael's pipeline (real SuBSENSE + blobs + DeepSORT + foot-point dwell) on railwayvids

Recordings analysed: 13/23 (2.10 h). Labelled clips on them: 305 (on track 58, too close 67, safe 177, unsure 0, near_unspecified (never scored) 3).

Check: re-computing Gael's dwell counter offline reproduces the logged per-frame ALARM status (exactly).

## On-track policy (ALARM only for vehicles on the tracks)

### Clip level (each labelled clip: alarmed or not)

| System | Unsure clips | n | F1 | Recall | Precision | FA rate |
|---|---|---|---|---|---|---|
| Gael [default] as shipped: area 3800-10000 px, dwell 30 frames | excluded | 302 | 0.27 | 0.33 (19/58) | 0.22 | 0.27 |
| Gael [default] as shipped: area 3800-10000 px, dwell 30 frames | counted as alarm | 302 | 0.27 | 0.33 (19/58) | 0.22 | 0.27 |
| Gael [default] as shipped: area 3800-10000 px, dwell 30 frames | counted as no alarm | 302 | 0.27 | 0.33 (19/58) | 0.22 | 0.27 |
| YOLO geometry (E8 rule, YOLO only) | excluded | 302 | 0.75 | 0.74 (43/58) | 0.77 | 0.05 |
| YOLO geometry (E8 rule, YOLO only) | counted as alarm | 302 | 0.75 | 0.74 (43/58) | 0.77 | 0.05 |
| YOLO geometry (E8 rule, YOLO only) | counted as no alarm | 302 | 0.75 | 0.74 (43/58) | 0.77 | 0.05 |

### Continuous (all alarms over the recordings; unsure excluded)

| System | Alarms/h | False/h | Unlabelled/h | Precision | Recall |
|---|---|---|---|---|---|
| Gael [default] as shipped: area 3800-10000 px, dwell 30 frames | 90.4 | 40.0 | 35.2 | 0.28 | 0.33 |
| YOLO geometry (E8 rule, YOLO only) | 26.6 | 5.7 | 1.4 | 0.77 | 0.74 |

## Merged policy (ALARM for on the tracks OR too close)

### Clip level (each labelled clip: alarmed or not)

| System | Unsure clips | n | F1 | Recall | Precision | FA rate |
|---|---|---|---|---|---|---|
| Gael [default] as shipped: area 3800-10000 px, dwell 30 frames | excluded | 302 | 0.33 | 0.28 (35/125) | 0.41 | 0.28 |
| Gael [default] as shipped: area 3800-10000 px, dwell 30 frames | counted as alarm | 302 | 0.33 | 0.28 (35/125) | 0.41 | 0.28 |
| Gael [default] as shipped: area 3800-10000 px, dwell 30 frames | counted as no alarm | 302 | 0.33 | 0.28 (35/125) | 0.41 | 0.28 |
| YOLO geometry (E8 rule, YOLO only) | excluded | 302 | 0.94 | 0.92 (115/125) | 0.97 | 0.02 |
| YOLO geometry (E8 rule, YOLO only) | counted as alarm | 302 | 0.94 | 0.92 (115/125) | 0.97 | 0.02 |
| YOLO geometry (E8 rule, YOLO only) | counted as no alarm | 302 | 0.94 | 0.92 (115/125) | 0.97 | 0.02 |

### Continuous (all alarms over the recordings; unsure excluded)

| System | Alarms/h | False/h | Unlabelled/h | Precision | Recall |
|---|---|---|---|---|---|
| Gael [default] as shipped: area 3800-10000 px, dwell 30 frames | 90.4 | 29.0 | 35.2 | 0.47 | 0.28 |
| YOLO geometry (E8 rule, YOLO only) | 53.3 | 1.9 | 2.4 | 0.96 | 0.92 |

## Offline variants of the decision stage (same SuBSENSE masks and tracks)

Gael's dwell counter re-run on the logged tracks with another 'in the zone' rule and dwell time. Clip level, unsure excluded.

| Rule | Dwell | On-track F1 / recall / FA | Merged F1 / recall / FA | Alarms/h | False/h (merged) |
|---|---|---|---|---|---|
| Gael: bottom-centre point inside zone | 30 frames (default) | 0.27 / 0.33 / 0.27 | 0.33 / 0.28 / 0.28 | 90.4 | 29.0 |
| Gael: bottom-centre point inside zone | 2 s | 0.22 / 0.17 / 0.09 | 0.22 / 0.14 / 0.08 | 21.9 | 6.7 |
| Gael: bottom-centre point inside zone | 3 s | 0.16 / 0.10 / 0.05 | 0.15 / 0.09 / 0.05 | 12.8 | 4.3 |
| Gael: bottom-centre point inside zone | 5 s | 0.16 / 0.10 / 0.04 | 0.14 / 0.08 / 0.03 | 9.0 | 2.4 |
| footprint overlaps zone >= 5% | 1 s | 0.34 / 0.57 / 0.42 | 0.44 / 0.46 / 0.44 | 163.6 | 54.7 |
| footprint overlaps zone >= 5% | 2 s | 0.35 / 0.34 / 0.14 | 0.31 / 0.22 / 0.15 | 40.9 | 13.8 |
| footprint overlaps zone >= 5% | 3 s | 0.29 / 0.24 / 0.09 | 0.25 / 0.16 / 0.10 | 25.2 | 8.6 |
| footprint overlaps zone >= 5% | 5 s | 0.24 / 0.17 / 0.06 | 0.19 / 0.11 / 0.06 | 15.2 | 4.3 |
| footprint on / within 0.75 box-heights | 1 s | 0.32 / 0.78 / 0.75 | 0.56 / 0.79 / 0.72 | 358.6 | 97.0 |
| footprint on / within 0.75 box-heights | 2 s | 0.33 / 0.41 / 0.25 | 0.40 / 0.34 / 0.25 | 66.6 | 20.5 |
| footprint on / within 0.75 box-heights | 3 s | 0.30 / 0.31 / 0.18 | 0.32 / 0.24 / 0.18 | 41.9 | 14.7 |
| footprint on / within 0.75 box-heights | 5 s | 0.24 / 0.19 / 0.09 | 0.24 / 0.15 / 0.08 | 21.9 | 5.7 |

## Where Gael's pipeline loses the alarm-worthy clips (default run)

Alarm-worthy clips (on track or too close): 125; caught 35, missed 90. Each missed clip is assigned to the first stage that fails on most of its event frames.

| Stage that fails | On-track missed | Too-close missed |
|---|---|---|
| 1 not foreground (absorbed / not seen by SuBSENSE) | 11 | 21 |
| 2 blob outside the area limits (too big) | 18 | 27 |
| 2 blob outside the area limits (too small) | 10 | 3 |

Average share of event frames (on-track clips):

| Clips | n | foreground blob in zone | blob within area limits | blob too big | blob too small | confirmed track foot in zone | mean max dwell (s) |
|---|---|---|---|---|---|---|---|
| caught | 19 | 0.81 | 0.27 | 0.29 | 0.25 | 0.42 | 4.1 |
| missed | 39 | 0.42 | 0.01 | 0.25 | 0.17 | 0.01 | 0.1 |

By site / lighting (merged policy, default run, clip recall):

| Subset | n | recall |
|---|---|---|
| 10th | 113 | 0.29 |
| bicentennial | 12 | 0.17 |
| day | 65 | 0.25 |
| dusk | 37 | 0.16 |
| night | 23 | 0.57 |
| stop lasts > 20 s | 22 | 0.41 |
| stop lasts <= 20 s | 103 | 0.25 |

Absorption on real stops (on-track stops that start >= 10 s into the recording and last >= 20 s): share of frames with a foreground blob in the zone, by seconds since the stop began:

| s after stop | 0 | 2 | 5 | 10 | 15 | 20 | 30 | 45 | 60 |
|---|---|---|---|---|---|---|---|---|---|
| foreground | 0.44 | 0.37 | 0.66 | 0.68 | 0.56 | 0.68 | 0.67 | 0.68 | 0.67 |

