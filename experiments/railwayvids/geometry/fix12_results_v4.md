# E19: Fixes 1 and 2 combined

E8 detections and stop grouping. Masks (YOLO11m-seg, COCO, no training) for 1343 of 1371 stops near any zone. Continuous 3.8 h, scored as E8. Settings were explored on the same data, so the numbers are optimistic.

## On-track policy

| Variant | Recall | False/h | Precision | F1 | 10th: recall / false/h | bicentennial: recall / false/h |
|---|---|---|---|---|---|---|
| E8: box, old zone, distance | 0.73 (85/117) | 3.4 | 0.84 | 0.78 | 0.76 / 4.4 | 0.69 / 2.5 |
| fix 1: cut-off-box rule, old zone | 0.77 (90/117) | 3.7 | 0.84 | 0.80 | 0.76 / 4.4 | 0.77 / 3.1 |
| fix 1: mask 1/4, old zone | 0.67 (78/117) | 2.9 | 0.85 | 0.75 | 0.75 / 3.3 | 0.60 / 2.5 |
| fix 1: mask 1/2, old zone | 0.78 (91/117) | 4.5 | 0.81 | 0.80 | 0.85 / 2.8 | 0.71 / 6.1 |
| fix 2a: box, new rail zone, distance | 0.72 (84/117) | 2.7 | 0.88 | 0.79 | 0.78 / 3.3 | 0.66 / 2.0 |
| fix 2a+2b: box, new rail zone, too-close areas | 0.72 (84/117) | 2.7 | 0.88 | 0.79 | 0.78 / 3.3 | 0.66 / 2.0 |
| 1+2: cut-off-box rule, new rail zone, distance | 0.77 (90/117) | 2.9 | 0.88 | 0.82 | 0.78 / 3.3 | 0.76 / 2.5 |
| 1+2: mask 1/4, new rail zone, distance | 0.63 (74/117) | 2.1 | 0.89 | 0.74 | 0.76 / 2.8 | 0.52 / 1.5 |
| 1+2: mask 1/2, new rail zone, distance | 0.80 (94/117) | 3.7 | 0.85 | 0.83 | 0.87 / 2.2 | 0.74 / 5.1 |
| 1+2: cut-off-box rule, new rail zone, too-close areas | 0.77 (90/117) | 2.9 | 0.88 | 0.82 | 0.78 / 3.3 | 0.76 / 2.5 |
| 1+2: mask 1/4, new rail zone, too-close areas | 0.63 (74/117) | 2.1 | 0.89 | 0.74 | 0.76 / 2.8 | 0.52 / 1.5 |
| 1+2: mask 1/2, new rail zone, too-close areas | 0.80 (94/117) | 3.7 | 0.85 | 0.83 | 0.87 / 2.2 | 0.74 / 5.1 |

## Merged policy (on the tracks OR too close)

| Variant | Recall | False/h | Precision | F1 | 10th: recall / false/h | bicentennial: recall / false/h |
|---|---|---|---|---|---|---|
| E8: box, old zone, distance | 0.90 (246/274) | 2.1 | 0.96 | 0.93 | 0.91 / 1.7 | 0.89 / 2.5 |
| fix 1: cut-off-box rule, old zone | 0.91 (249/274) | 2.1 | 0.96 | 0.93 | 0.91 / 1.7 | 0.90 / 2.5 |
| fix 1: mask 1/4, old zone | 0.88 (240/274) | 1.9 | 0.97 | 0.92 | 0.90 / 1.7 | 0.86 / 2.0 |
| fix 1: mask 1/2, old zone | 0.89 (243/274) | 1.9 | 0.97 | 0.92 | 0.91 / 1.7 | 0.87 / 2.0 |
| fix 2a: box, new rail zone, distance | 0.88 (242/274) | 4.8 | 0.92 | 0.90 | 0.91 / 1.7 | 0.86 / 7.6 |
| fix 2a+2b: box, new rail zone, too-close areas | 0.93 (254/274) | 5.0 | 0.91 | 0.92 | 0.95 / 6.7 | 0.91 / 3.6 |
| 1+2: cut-off-box rule, new rail zone, distance | 0.89 (244/274) | 4.8 | 0.92 | 0.90 | 0.91 / 1.7 | 0.87 / 7.6 |
| 1+2: mask 1/4, new rail zone, distance | 0.87 (238/274) | 2.4 | 0.96 | 0.91 | 0.90 / 1.7 | 0.85 / 3.1 |
| 1+2: mask 1/2, new rail zone, distance | 0.89 (243/274) | 2.4 | 0.96 | 0.92 | 0.91 / 1.7 | 0.87 / 3.1 |
| 1+2: cut-off-box rule, new rail zone, too-close areas | 0.93 (254/274) | 5.0 | 0.91 | 0.92 | 0.95 / 6.7 | 0.91 / 3.6 |
| 1+2: mask 1/4, new rail zone, too-close areas | 0.92 (252/274) | 4.2 | 0.92 | 0.92 | 0.94 / 5.0 | 0.90 / 3.6 |
| 1+2: mask 1/2, new rail zone, too-close areas | 0.90 (247/274) | 3.4 | 0.94 | 0.92 | 0.90 / 3.9 | 0.90 / 3.1 |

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
