# E16: Fix 1 - where the stopped vehicle touches the ground

E8 detections and stop grouping; only the footprint changes. Masks from YOLO11m-seg (COCO, no training) for 1334 of 1361 stops near the zone (the rest fall back to the box). Continuous 3.8 h, scored as E8.

## On-track policy (ALARM only on the tracks)

| Footprint | Recall | False/h | Precision | F1 | 10th: recall / false/h | bicentennial: recall / false/h |
|---|---|---|---|---|---|---|
| box, bottom 1/4 (E8) | 0.75 (76/102) | 3.4 | 0.83 | 0.78 | 0.79 / 4.4 | 0.70 / 2.5 |
| box, bottom 1/3 | 0.76 (78/102) | 4.0 | 0.81 | 0.79 | 0.79 / 3.9 | 0.74 / 4.1 |
| box, bottom 1/2 | 0.77 (79/102) | 4.5 | 0.81 | 0.79 | 0.81 / 3.3 | 0.74 / 5.6 |
| box 1/4; 1/2 if cut off at the image bottom | 0.79 (81/102) | 3.7 | 0.84 | 0.81 | 0.79 / 4.4 | 0.80 / 3.1 |
| mask, bottom 1/4 | 0.68 (69/102) | 2.9 | 0.84 | 0.75 | 0.77 / 3.3 | 0.59 / 2.5 |
| mask, bottom 1/3 | 0.70 (71/102) | 3.7 | 0.81 | 0.75 | 0.79 / 3.3 | 0.61 / 4.1 |
| mask, bottom 1/2 | 0.80 (82/102) | 4.2 | 0.81 | 0.81 | 0.90 / 2.8 | 0.72 / 5.6 |

- box: picked on 10th -> box, bottom 1/2; on bicentennial: recall 0.74 vs E8 0.70, false/h 5.6 vs E8 2.5
- box: picked on bicentennial -> box, bottom 1/4 (E8); on 10th: recall 0.79 vs E8 0.79, false/h 4.4 vs E8 4.4
- seg: picked on 10th -> mask, bottom 1/2; on bicentennial: recall 0.72 vs E8 0.70, false/h 5.6 vs E8 2.5
- seg: picked on bicentennial -> mask, bottom 1/2; on 10th: recall 0.90 vs E8 0.79, false/h 2.8 vs E8 4.4

## Merged policy (on the tracks OR too close)

| Footprint | Recall | False/h | Precision | F1 | 10th: recall / false/h | bicentennial: recall / false/h |
|---|---|---|---|---|---|---|
| box, bottom 1/4 (E8) | 0.93 (158/169) | 5.3 | 0.88 | 0.91 | 0.93 / 5.0 | 0.94 / 5.6 |
| box, bottom 1/3 | 0.93 (158/169) | 5.0 | 0.88 | 0.91 | 0.93 / 5.0 | 0.94 / 5.1 |
| box, bottom 1/2 | 0.94 (159/169) | 5.3 | 0.88 | 0.91 | 0.93 / 5.5 | 0.95 / 5.1 |
| box 1/4; 1/2 if cut off at the image bottom | 0.94 (159/169) | 5.3 | 0.88 | 0.91 | 0.93 / 5.0 | 0.95 / 5.6 |
| mask, bottom 1/4 | 0.93 (158/169) | 3.7 | 0.91 | 0.92 | 0.95 / 3.9 | 0.93 / 3.6 |
| mask, bottom 1/3 | 0.94 (159/169) | 3.7 | 0.91 | 0.93 | 0.95 / 3.9 | 0.94 / 3.6 |
| mask, bottom 1/2 | 0.94 (159/169) | 4.0 | 0.91 | 0.92 | 0.95 / 4.4 | 0.94 / 3.6 |

- box: picked on 10th -> box, bottom 1/4 (E8); on bicentennial: recall 0.94 vs E8 0.94, false/h 5.6 vs E8 5.6
- box: picked on bicentennial -> box, bottom 1/2; on 10th: recall 0.93 vs E8 0.93, false/h 5.5 vs E8 5.0
- seg: picked on 10th -> mask, bottom 1/4; on bicentennial: recall 0.93 vs E8 0.94, false/h 3.6 vs E8 5.6
- seg: picked on bicentennial -> mask, bottom 1/2; on 10th: recall 0.95 vs E8 0.93, false/h 4.4 vs E8 5.0

