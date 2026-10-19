# E15: Error audit of YOLO geometry (E8 setup, merged and on-track policies)

Every miss and false alarm of the E8 YOLO-only system (YOLO11n 960 px, 5 fps, all 23 recordings), first sorted automatically by the stage that fails (`error_audit.py`), then checked by eye on a drawing of each case (`data/error_audit/case*.jpg`: zone yellow, all boxes green, the stop's median box and footprint magenta).

| Cause (checked) | Merged misses (of 11) | On-track misses (of 26) | Merged false alarms (of 20) |
|---|---|---|---|
| Detector: boxes unstable (storm / camera shake) or intermittent (night IR) | 3 | 2 | 0 |
| Geometry: vehicle near the camera; box cut off at the image edge or tilted, so the bottom-quarter footprint lands in front of the rails | 3 | 11 | 0 |
| Geometry: drawn zone ends before the far rail, where vehicles stop | 1 | 7 | 0 |
| Geometry: vehicle waiting on the far approach / cross road next to the zone's end (box-height distance too lenient for small, distant boxes) | 0 | 2 | 13 |
| Standing-still rule: slow crawl or a long truck passes the IoU >= 0.5 test while moving | 1 | 0 | 6 |
| Timing: stop shorter than ~3-4 s, or the stop starts at the very end of the clip (the 3-s rule fires after it) | 3 | 4 | 0 |
| Label: brief stop past the stop line, labelled safe | 0 | 0 | 1 |

Automatic first-stage triage, for reference: miss_merged: B standing still 4, C geometry 4, E too short 3; miss_on: C geometry 19, E too short 4, B standing still 2, C geometry 1; false_alarm: F alarm from a close stop 14, F alarm from a on stop 6
No case had no vehicle box near the zone (category A was empty). Every missed vehicle was detected; the errors are in how detections are turned into a decision.

## Cases

 | # | Type | Clip | Sub-label | Light | Stop (s) | Overlap | Dist (box-h) | Cause |
|---|---|---|---|---|---|---|---|---|
| 0 | miss_merged | c080_10th_DSCF0348 | near_foul_zone | dusk | 2.8 | 0.0 | 0.35 | Detector |
| 1 | miss_merged | c082_10th_DSCF0348 | on_track_slow_long | dusk | 3.8 | 0.0 | 0.88 | Geometry |
| 2 | miss_merged | c083_10th_DSCF0348 | near_foul_zone | dusk | 37.8 | 0.0 | 0.2 | Timing |
| 3 | miss_merged | c086_10th_DSCF0348 | on_track_partial | dusk | 1.6 | 0.0 | 1.31 | Detector |
| 4 | miss_merged | c111_10th_DSCF0390 | near_foul_zone | dusk | 1.2 | 0.622 | 0.0 | Standing-still rule |
| 5 | miss_merged | c200_bicentennial_DSCF0066 | on_track_slow_long | night | 1.0 | 0.0 | 0.45 | Detector |
| 6 | miss_merged | c238_bicentennial_DSCF0383 | near_foul_zone | day | 59.6 | 0.0 | 0.99 | Geometry |
| 7 | miss_merged | c241_bicentennial_DSCF0383 | on_track_full | day | 3.8 | 0.567 | 0.0 | Timing |
| 8 | miss_merged | c256_bicentennial_DSCF0384 | on_track_partial | day | 6.2 | 0.0 | 0.12 | Timing |
| 9 | miss_merged | c259_bicentennial_DSCF0385 | near_foul_zone | day | 78.0 | 0.0 | 1.04 | Geometry |
| 10 | miss_merged | c265_bicentennial_DSCF0385 | near_foul_zone | day | 86.8 | 0.0 | 1.08 | Geometry |
| 11 | miss_on | c035_10th_DSCF0311 | on_track_partial | day | 16.8 | 0.102 | 0.0 | Timing |
| 12 | miss_on | c056_10th_DSCF0315 | on_track_partial | day | 10.4 | 0.0 | 0.1 | Geometry |
| 13 | miss_on | c066_10th_DSCF0344 | on_track_partial | dusk | 35.4 | 0.0 | 0.01 | Geometry |
| 14 | miss_on | c067_10th_DSCF0344 | on_track_partial | dusk | 35.4 | 0.0 | 0.01 | Geometry |
| 15 | miss_on | c068_10th_DSCF0344 | on_track_partial | dusk | 35.4 | 0.0 | 0.01 | Geometry |
| 16 | miss_on | c069_10th_DSCF0344 | on_track_full | dusk | 35.4 | 0.0 | 0.01 | Geometry |
| 17 | miss_on | c070_10th_DSCF0344 | on_track_full | dusk | 15.4 | 0.155 | 0.0 | Timing |
| 18 | miss_on | c075_10th_DSCF0348 | on_track_partial | dusk | 7.0 | 0.024 | 0.0 | Geometry |
| 19 | miss_on | c082_10th_DSCF0348 | on_track_slow_long | dusk | 3.8 | 0.0 | 0.88 | Geometry |
| 20 | miss_on | c086_10th_DSCF0348 | on_track_partial | dusk | 1.6 | 0.0 | 1.31 | Detector |
| 21 | miss_on | c120_bicentennial_DSCF0009 | on_track_full | day | 12.6 | 0.0 | 0.07 | Geometry |
| 22 | miss_on | bicentennial_ontracks_clip5 | on_track_full | day | 81.8 | 0.0 | 0.01 | Geometry |
| 23 | miss_on | c137_bicentennial_DSCF0015 | on_track_partial | day | 3.0 | 0.0 | 0.06 | Geometry |
| 24 | miss_on | y055_bicentennial_DSCF0053 | on_track_full | day | 4.6 | 0.035 | 0.0 | Geometry |
| 25 | miss_on | c181_bicentennial_DSCF0064 | on_track_partial | night | 43.8 | 0.0 | 0.21 | Geometry |
| 26 | miss_on | c192_bicentennial_DSCF0064 | on_track_full | night | 25.6 | 0.0 | 0.15 | Geometry |
| 27 | miss_on | bicentennial_ontracks_clip13 | on_track_full | night | 21.6 | 0.0 | 0.01 | Geometry |
| 28 | miss_on | c200_bicentennial_DSCF0066 | on_track_slow_long | night | 1.0 | 0.0 | 0.45 | Detector |
| 29 | miss_on | bicentennial_ontracks_clip14 | on_track_full | night | 5.0 | 0.0 | 0.05 | Geometry |
| 30 | miss_on | bicentennial_ontracks_clip10 | on_track_full | day | 32.4 | 0.0 | 0.0 | Geometry |
| 31 | miss_on | c224_bicentennial_DSCF0350 | on_track_full | day | 4.6 | 0.014 | 0.0 | Geometry |
| 32 | miss_on | c241_bicentennial_DSCF0383 | on_track_full | day | 3.8 | 0.567 | 0.0 | Timing |
| 33 | miss_on | c243_bicentennial_DSCF0383 | on_track_full | day | 19.0 | 0.4 | 0.0 | Timing |
| 34 | miss_on | c256_bicentennial_DSCF0384 | on_track_partial | day | 6.2 | 0.0 | 0.12 | Geometry |
| 35 | miss_on | c257_bicentennial_DSCF0384 | on_track_full | day | 6.2 | 0.0 | 0.12 | Geometry |
| 36 | miss_on | bicentennial_ontracks_clip4 | on_track_full | day | 33.4 | 0.043 | 0.0 | Geometry |
| 37 | false_alarm | 10th_normal_clip6 | moving_normal | night | 10.0 | 0.0 | 0.74 | Geometry |
| 38 | false_alarm | c025_10th_DSCF0302 | moving_normal | night | 3.4 | 0.0 | 0.36 | Geometry |
| 39 | false_alarm | y014_10th_DSCF0315 | moving_normal | day | 3.2 | 0.28 | 0.0 | Standing-still rule |
| 40 | false_alarm | 10th_normal_clip5 | moving_normal | day | 75.4 | 0.0 | 0.63 | Geometry |
| 41 | false_alarm | y035_10th_DSCF0373 | moving_normal | day | 3.0 | 0.313 | 0.0 | Standing-still rule |
| 42 | false_alarm | 10th_normal_clip10 | moving_normal | day | 4.8 | 0.0 | 0.43 | Geometry |
| 43 | false_alarm | y037_10th_DSCF0375 | moving_normal | day | 3.0 | 0.128 | 0.0 | Standing-still rule |
| 44 | false_alarm | y044_10th_DSCF0390 | moving_normal | dusk | 3.2 | 0.168 | 0.0 | Standing-still rule |
| 45 | false_alarm | y044_10th_DSCF0390 | moving_normal | dusk | 3.2 | 0.228 | 0.0 | Standing-still rule |
| 46 | false_alarm | c122_bicentennial_DSCF0009 | moving_normal | day | 76.8 | 0.0 | 0.69 | Geometry |
| 47 | false_alarm | y046_bicentennial_DSCF0009 | moving_normal | day | 3.4 | 0.0 | 0.31 | Geometry |
| 48 | false_alarm | y047_bicentennial_DSCF0015 | moving_normal | day | 3.0 | 0.67 | 0.0 | Geometry |
| 49 | false_alarm | y048_bicentennial_DSCF0017 | moving_normal | day | 4.0 | 0.0 | 0.56 | Geometry |
| 50 | false_alarm | y056_bicentennial_DSCF0064 | moving_normal | night | 3.0 | 0.0 | 0.16 | Standing-still rule |
| 51 | false_alarm | y059_bicentennial_DSCF0066 | moving_normal | night | 12.8 | 0.0 | 0.71 | Geometry |
| 52 | false_alarm | c203_bicentennial_DSCF0066 | moving_normal | night | 3.2 | 0.0 | 0.37 | Geometry |
| 53 | false_alarm | y061_bicentennial_DSCF0066 | moving_normal | night | 6.8 | 0.0 | 0.71 | Geometry |
| 54 | false_alarm | bicentennial_normal_clip2 | moving_normal | night | 4.0 | 0.0 | 0.33 | Geometry |
| 55 | false_alarm | c218_bicentennial_DSCF0350 | moving_slow_or_brief_stop | day | 5.0 | 0.0 | 0.34 | Label |
| 56 | false_alarm | bicentennial_normal_clip1 | moving_normal | day | 79.2 | 0.0 | 0.26 | Geometry |
