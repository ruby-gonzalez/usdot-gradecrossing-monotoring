# E19: Fixes 1 and 2 combined

E8 detections and stop grouping. Masks (YOLO11m-seg, COCO, no training) for 1343 of 1371 stops near any zone. Continuous 3.8 h, scored as E8. Settings were explored on the same data, so the numbers are optimistic.

## On-track policy

| Variant | Recall | False/h | Precision | F1 | 10th: recall / false/h | bicentennial: recall / false/h |
|---|---|---|---|---|---|---|
| E8: box, old zone, distance | 0.75 (76/102) | 3.4 | 0.83 | 0.78 | 0.79 / 4.4 | 0.70 / 2.5 |
| fix 1: cut-off-box rule, old zone | 0.79 (81/102) | 3.7 | 0.84 | 0.81 | 0.79 / 4.4 | 0.80 / 3.1 |
| fix 1: mask 1/4, old zone | 0.68 (69/102) | 2.9 | 0.84 | 0.75 | 0.77 / 3.3 | 0.59 / 2.5 |
| fix 1: mask 1/2, old zone | 0.80 (82/102) | 4.5 | 0.80 | 0.80 | 0.90 / 3.3 | 0.72 / 5.6 |
| fix 2a: box, new rail zone, distance | 0.78 (80/102) | 2.4 | 0.88 | 0.83 | 0.81 / 3.3 | 0.76 / 1.5 |
| fix 2a+2b: box, new rail zone, too-close areas | 0.78 (80/102) | 2.4 | 0.88 | 0.83 | 0.81 / 3.3 | 0.76 / 1.5 |
| 1+2: cut-off-box rule, new rail zone, distance | 0.84 (86/102) | 2.7 | 0.89 | 0.86 | 0.81 / 3.3 | 0.87 / 2.0 |
| 1+2: mask 1/4, new rail zone, distance | 0.69 (70/102) | 1.9 | 0.90 | 0.78 | 0.79 / 2.8 | 0.59 / 1.0 |
| 1+2: mask 1/2, new rail zone, distance | 0.83 (85/102) | 4.0 | 0.83 | 0.83 | 0.92 / 2.8 | 0.76 / 5.1 |
| 1+2: cut-off-box rule, new rail zone, too-close areas | 0.84 (86/102) | 2.7 | 0.89 | 0.86 | 0.81 / 3.3 | 0.87 / 2.0 |
| 1+2: mask 1/4, new rail zone, too-close areas | 0.69 (70/102) | 1.9 | 0.90 | 0.78 | 0.79 / 2.8 | 0.59 / 1.0 |
| 1+2: mask 1/2, new rail zone, too-close areas | 0.83 (85/102) | 4.0 | 0.83 | 0.83 | 0.92 / 2.8 | 0.76 / 5.1 |

## Merged policy (on the tracks OR too close)

| Variant | Recall | False/h | Precision | F1 | 10th: recall / false/h | bicentennial: recall / false/h |
|---|---|---|---|---|---|---|
| E8: box, old zone, distance | 0.93 (158/169) | 5.3 | 0.88 | 0.91 | 0.93 / 5.0 | 0.94 / 5.6 |
| fix 1: cut-off-box rule, old zone | 0.94 (159/169) | 5.3 | 0.88 | 0.91 | 0.93 / 5.0 | 0.95 / 5.6 |
| fix 1: mask 1/4, old zone | 0.93 (158/169) | 3.7 | 0.91 | 0.92 | 0.95 / 3.9 | 0.93 / 3.6 |
| fix 1: mask 1/2, old zone | 0.94 (159/169) | 4.0 | 0.91 | 0.92 | 0.95 / 4.4 | 0.94 / 3.6 |
| fix 2a: box, new rail zone, distance | 0.93 (158/169) | 5.8 | 0.87 | 0.90 | 0.93 / 5.0 | 0.94 / 6.6 |
| fix 2a+2b: box, new rail zone, too-close areas | 0.95 (161/169) | 6.1 | 0.86 | 0.91 | 0.95 / 8.9 | 0.96 / 3.6 |
| 1+2: cut-off-box rule, new rail zone, distance | 0.93 (158/169) | 5.8 | 0.87 | 0.90 | 0.93 / 5.0 | 0.94 / 6.6 |
| 1+2: mask 1/4, new rail zone, distance | 0.93 (158/169) | 4.5 | 0.90 | 0.91 | 0.95 / 3.9 | 0.93 / 5.1 |
| 1+2: mask 1/2, new rail zone, distance | 0.94 (159/169) | 4.5 | 0.90 | 0.92 | 0.95 / 4.4 | 0.94 / 4.6 |
| 1+2: cut-off-box rule, new rail zone, too-close areas | 0.95 (161/169) | 6.1 | 0.86 | 0.91 | 0.95 / 8.9 | 0.96 / 3.6 |
| 1+2: mask 1/4, new rail zone, too-close areas | 0.95 (161/169) | 5.3 | 0.88 | 0.91 | 0.95 / 7.8 | 0.96 / 3.1 |
| 1+2: mask 1/2, new rail zone, too-close areas | 0.94 (159/169) | 4.5 | 0.89 | 0.92 | 0.92 / 6.1 | 0.96 / 3.1 |

## Audited E15 errors fixed (misses recovered / false alarms removed)

- E8: box, old zone, distance: 
- fix 1: cut-off-box rule, old zone: miss_merged Geometry vehicle near the camera; box c 1/3; miss_on Geometry vehicle near the camera; box c 5/11
- fix 1: mask 1/4, old zone: FA Geometry vehicle waiting on the far app 6/13; miss_merged Geometry drawn zone ends before the far 1/1
- fix 1: mask 1/2, old zone: FA Geometry vehicle waiting on the far app 4/13; miss_merged Geometry drawn zone ends before the far 1/1; miss_on Geometry drawn zone ends before the far 5/7; miss_on Geometry vehicle near the camera; box c 7/11; miss_on Timing stop shorter than ~3-4 s, or t 1/4
- fix 2a: box, new rail zone, distance: FA Geometry vehicle waiting on the far app 1/13; miss_merged Timing stop shorter than ~3-4 s, or t 1/3; miss_on Geometry drawn zone ends before the far 1/7; miss_on Geometry vehicle near the camera; box c 3/11; miss_on Timing stop shorter than ~3-4 s, or t 1/4
- fix 2a+2b: box, new rail zone, too-close areas: FA Geometry vehicle waiting on the far app 5/13; miss_merged Geometry drawn zone ends before the far 1/1; miss_merged Geometry vehicle near the camera; box c 2/3; miss_on Geometry drawn zone ends before the far 1/7; miss_on Geometry vehicle near the camera; box c 3/11; miss_on Timing stop shorter than ~3-4 s, or t 1/4
- 1+2: cut-off-box rule, new rail zone, distance: FA Geometry vehicle waiting on the far app 1/13; miss_merged Timing stop shorter than ~3-4 s, or t 1/3; miss_on Geometry drawn zone ends before the far 1/7; miss_on Geometry vehicle near the camera; box c 9/11; miss_on Timing stop shorter than ~3-4 s, or t 1/4
- 1+2: mask 1/4, new rail zone, distance: FA Geometry vehicle waiting on the far app 4/13; miss_merged Geometry drawn zone ends before the far 1/1; miss_on Geometry drawn zone ends before the far 1/7
- 1+2: mask 1/2, new rail zone, distance: FA Geometry vehicle waiting on the far app 3/13; miss_merged Geometry drawn zone ends before the far 1/1; miss_on Geometry drawn zone ends before the far 5/7; miss_on Geometry vehicle near the camera; box c 7/11; miss_on Timing stop shorter than ~3-4 s, or t 2/4
- 1+2: cut-off-box rule, new rail zone, too-close areas: FA Geometry vehicle waiting on the far app 5/13; miss_merged Geometry drawn zone ends before the far 1/1; miss_merged Geometry vehicle near the camera; box c 2/3; miss_on Geometry drawn zone ends before the far 1/7; miss_on Geometry vehicle near the camera; box c 9/11; miss_on Timing stop shorter than ~3-4 s, or t 1/4
- 1+2: mask 1/4, new rail zone, too-close areas: FA Geometry vehicle waiting on the far app 7/13; FA Standing-still rule slow crawl or a long truck pas 1/6; miss_merged Geometry drawn zone ends before the far 1/1; miss_merged Geometry vehicle near the camera; box c 2/3; miss_on Geometry drawn zone ends before the far 1/7
- 1+2: mask 1/2, new rail zone, too-close areas: FA Geometry vehicle waiting on the far app 7/13; FA Standing-still rule slow crawl or a long truck pas 2/6; miss_merged Geometry drawn zone ends before the far 1/1; miss_merged Geometry vehicle near the camera; box c 2/3; miss_on Geometry drawn zone ends before the far 5/7; miss_on Geometry vehicle near the camera; box c 7/11; miss_on Timing stop shorter than ~3-4 s, or t 2/4
