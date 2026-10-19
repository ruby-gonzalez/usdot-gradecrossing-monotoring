# E13: Gael's pipeline (real SuBSENSE + blobs + DeepSORT + foot-point dwell) on railwayvids

Recordings analysed: 13/23 (2.10 h). Labelled clips on them: 186 (on track 50, too close 29, safe 75, unsure 6, near_unspecified (never scored) 26).

Check: re-computing Gael's dwell counter offline reproduces the logged per-frame ALARM status (exactly).

## On-track policy (ALARM only for vehicles on the tracks)

### Clip level (each labelled clip: alarmed or not)

| System | Unsure clips | n | F1 | Recall | Precision | FA rate |
|---|---|---|---|---|---|---|
| Gael [default] as shipped: area 3800-10000 px, dwell 30 frames | excluded | 154 | 0.34 | 0.32 (16/50) | 0.36 | 0.27 |
| Gael [default] as shipped: area 3800-10000 px, dwell 30 frames | counted as alarm | 160 | 0.37 | 0.34 (19/56) | 0.40 | 0.27 |
| Gael [default] as shipped: area 3800-10000 px, dwell 30 frames | counted as no alarm | 160 | 0.33 | 0.32 (16/50) | 0.34 | 0.28 |
| YOLO geometry (E8 rule, YOLO only) | excluded | 154 | 0.78 | 0.78 (39/50) | 0.78 | 0.11 |
| YOLO geometry (E8 rule, YOLO only) | counted as alarm | 160 | 0.76 | 0.73 (41/56) | 0.79 | 0.11 |
| YOLO geometry (E8 rule, YOLO only) | counted as no alarm | 160 | 0.76 | 0.78 (39/50) | 0.75 | 0.12 |

### Continuous (all alarms over the recordings; unsure excluded)

| System | Alarms/h | False/h | Unlabelled/h | Precision | Recall |
|---|---|---|---|---|---|
| Gael [default] as shipped: area 3800-10000 px, dwell 30 frames | 90.4 | 18.1 | 58.5 | 0.43 | 0.32 |
| YOLO geometry (E8 rule, YOLO only) | 26.6 | 5.7 | 2.9 | 0.76 | 0.78 |

## Merged policy (ALARM for on the tracks OR too close)

### Clip level (each labelled clip: alarmed or not)

| System | Unsure clips | n | F1 | Recall | Precision | FA rate |
|---|---|---|---|---|---|---|
| Gael [default] as shipped: area 3800-10000 px, dwell 30 frames | excluded | 154 | 0.36 | 0.28 (22/79) | 0.50 | 0.29 |
| Gael [default] as shipped: area 3800-10000 px, dwell 30 frames | counted as alarm | 160 | 0.38 | 0.29 (25/85) | 0.53 | 0.29 |
| Gael [default] as shipped: area 3800-10000 px, dwell 30 frames | counted as no alarm | 160 | 0.35 | 0.28 (22/79) | 0.47 | 0.31 |
| YOLO geometry (E8 rule, YOLO only) | excluded | 154 | 0.89 | 0.94 (74/79) | 0.84 | 0.19 |
| YOLO geometry (E8 rule, YOLO only) | counted as alarm | 160 | 0.87 | 0.89 (76/85) | 0.84 | 0.19 |
| YOLO geometry (E8 rule, YOLO only) | counted as no alarm | 160 | 0.88 | 0.94 (74/79) | 0.82 | 0.20 |

### Continuous (all alarms over the recordings; unsure excluded)

| System | Alarms/h | False/h | Unlabelled/h | Precision | Recall |
|---|---|---|---|---|---|
| Gael [default] as shipped: area 3800-10000 px, dwell 30 frames | 90.4 | 13.3 | 58.5 | 0.58 | 0.28 |
| YOLO geometry (E8 rule, YOLO only) | 53.3 | 5.7 | 12.4 | 0.86 | 0.94 |

## Offline variants of the decision stage (same SuBSENSE masks and tracks)

Gael's dwell counter re-run on the logged tracks with another 'in the zone' rule and dwell time. Clip level, unsure excluded.

| Rule | Dwell | On-track F1 / recall / FA | Merged F1 / recall / FA | Alarms/h | False/h (merged) |
|---|---|---|---|---|---|
| Gael: bottom-centre point inside zone | 30 frames (default) | 0.34 / 0.32 / 0.27 | 0.36 / 0.28 / 0.29 | 90.4 | 13.3 |
| Gael: bottom-centre point inside zone | 2 s | 0.29 / 0.18 / 0.04 | 0.24 / 0.14 / 0.03 | 21.9 | 1.0 |
| Gael: bottom-centre point inside zone | 3 s | 0.20 / 0.12 / 0.04 | 0.18 / 0.10 / 0.03 | 12.8 | 1.0 |
| Gael: bottom-centre point inside zone | 5 s | 0.20 / 0.12 / 0.04 | 0.18 / 0.10 / 0.03 | 9.0 | 1.0 |
| footprint overlaps zone >= 5% | 1 s | 0.47 / 0.58 / 0.42 | 0.54 / 0.52 / 0.43 | 163.6 | 27.6 |
| footprint overlaps zone >= 5% | 2 s | 0.49 / 0.38 / 0.08 | 0.42 / 0.28 / 0.07 | 40.9 | 2.9 |
| footprint overlaps zone >= 5% | 3 s | 0.40 / 0.28 / 0.06 | 0.34 / 0.22 / 0.04 | 25.2 | 1.4 |
| footprint overlaps zone >= 5% | 5 s | 0.31 / 0.20 / 0.04 | 0.26 / 0.15 / 0.03 | 15.2 | 1.0 |
| footprint on / within 0.75 box-heights | 1 s | 0.45 / 0.78 / 0.80 | 0.63 / 0.80 / 0.79 | 358.6 | 47.6 |
| footprint on / within 0.75 box-heights | 2 s | 0.50 / 0.46 / 0.18 | 0.55 / 0.42 / 0.12 | 66.6 | 4.8 |
| footprint on / within 0.75 box-heights | 3 s | 0.42 / 0.34 / 0.12 | 0.48 / 0.33 / 0.05 | 41.9 | 1.9 |
| footprint on / within 0.75 box-heights | 5 s | 0.32 / 0.22 / 0.08 | 0.35 / 0.22 / 0.03 | 21.9 | 1.0 |

## Where Gael's pipeline loses the alarm-worthy clips (default run)

Alarm-worthy clips (on track or too close): 79; caught 22, missed 57. Each missed clip is assigned to the first stage that fails on most of its event frames.

| Stage that fails | On-track missed | Too-close missed |
|---|---|---|
| 1 not foreground (absorbed / not seen by SuBSENSE) | 9 | 6 |
| 2 blob outside the area limits (too big) | 15 | 14 |
| 2 blob outside the area limits (too small) | 10 | 3 |

Average share of event frames (on-track clips):

| Clips | n | foreground blob in zone | blob within area limits | blob too big | blob too small | confirmed track foot in zone | mean max dwell (s) |
|---|---|---|---|---|---|---|---|
| caught | 16 | 0.84 | 0.29 | 0.30 | 0.25 | 0.44 | 4.7 |
| missed | 34 | 0.42 | 0.01 | 0.22 | 0.19 | 0.01 | 0.1 |

By site / lighting (merged policy, default run, clip recall):

| Subset | n | recall |
|---|---|---|
| 10th | 70 | 0.29 |
| bicentennial | 9 | 0.22 |
| day | 41 | 0.29 |
| dusk | 25 | 0.20 |
| night | 13 | 0.38 |
| stop lasts > 20 s | 14 | 0.43 |
| stop lasts <= 20 s | 65 | 0.25 |

Absorption on real stops (on-track stops that start >= 10 s into the recording and last >= 20 s): share of frames with a foreground blob in the zone, by seconds since the stop began:

| s after stop | 0 | 2 | 5 | 10 | 15 | 20 | 30 | 45 | 60 |
|---|---|---|---|---|---|---|---|---|---|
| foreground | 0.51 | 0.43 | 0.65 | 0.78 | 0.65 | 0.78 | 0.67 | 0.68 | 0.67 |

