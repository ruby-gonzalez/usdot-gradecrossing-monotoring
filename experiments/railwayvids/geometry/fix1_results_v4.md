# E16: Fix 1 - where the stopped vehicle touches the ground

E8 detections and stop grouping; only the footprint changes. Masks from YOLO11m-seg (COCO, no training) for 1334 of 1361 stops near the zone (the rest fall back to the box). Continuous 3.8 h, scored as E8.

## On-track policy (ALARM only on the tracks)

| Footprint | Recall | False/h | Precision | F1 | 10th: recall / false/h | bicentennial: recall / false/h |
|---|---|---|---|---|---|---|
| box, bottom 1/4 (E8) | 0.73 (85/117) | 3.4 | 0.84 | 0.78 | 0.76 / 4.4 | 0.69 / 2.5 |
| box, bottom 1/3 | 0.74 (87/117) | 4.0 | 0.82 | 0.78 | 0.76 / 3.9 | 0.73 / 4.1 |
| box, bottom 1/2 | 0.75 (88/117) | 4.5 | 0.82 | 0.78 | 0.78 / 2.8 | 0.73 / 6.1 |
| box 1/4; 1/2 if cut off at the image bottom | 0.77 (90/117) | 3.7 | 0.84 | 0.80 | 0.76 / 4.4 | 0.77 / 3.1 |
| mask, bottom 1/4 | 0.67 (78/117) | 2.9 | 0.85 | 0.75 | 0.75 / 3.3 | 0.60 / 2.5 |
| mask, bottom 1/3 | 0.68 (80/117) | 3.7 | 0.82 | 0.75 | 0.76 / 3.3 | 0.61 / 4.1 |
| mask, bottom 1/2 | 0.78 (91/117) | 4.2 | 0.82 | 0.80 | 0.85 / 2.2 | 0.71 / 6.1 |

- box: picked on 10th -> box, bottom 1/2; on bicentennial: recall 0.73 vs E8 0.69, false/h 6.1 vs E8 2.5
- box: picked on bicentennial -> box, bottom 1/4 (E8); on 10th: recall 0.76 vs E8 0.76, false/h 4.4 vs E8 4.4
- seg: picked on 10th -> mask, bottom 1/2; on bicentennial: recall 0.71 vs E8 0.69, false/h 6.1 vs E8 2.5
- seg: picked on bicentennial -> mask, bottom 1/2; on 10th: recall 0.85 vs E8 0.76, false/h 2.2 vs E8 4.4

## Merged policy (on the tracks OR too close)

| Footprint | Recall | False/h | Precision | F1 | 10th: recall / false/h | bicentennial: recall / false/h |
|---|---|---|---|---|---|---|
| box, bottom 1/4 (E8) | 0.90 (246/274) | 2.1 | 0.96 | 0.93 | 0.91 / 1.7 | 0.89 / 2.5 |
| box, bottom 1/3 | 0.90 (246/274) | 2.1 | 0.96 | 0.93 | 0.91 / 1.7 | 0.89 / 2.5 |
| box, bottom 1/2 | 0.91 (250/274) | 2.1 | 0.96 | 0.94 | 0.92 / 1.7 | 0.90 / 2.5 |
| box 1/4; 1/2 if cut off at the image bottom | 0.91 (249/274) | 2.1 | 0.96 | 0.93 | 0.91 / 1.7 | 0.90 / 2.5 |
| mask, bottom 1/4 | 0.88 (240/274) | 1.9 | 0.97 | 0.92 | 0.90 / 1.7 | 0.86 / 2.0 |
| mask, bottom 1/3 | 0.88 (242/274) | 1.9 | 0.97 | 0.92 | 0.91 / 1.7 | 0.87 / 2.0 |
| mask, bottom 1/2 | 0.89 (243/274) | 1.9 | 0.97 | 0.92 | 0.91 / 1.7 | 0.87 / 2.0 |

- box: picked on 10th -> box, bottom 1/2; on bicentennial: recall 0.90 vs E8 0.89, false/h 2.5 vs E8 2.5
- box: picked on bicentennial -> box, bottom 1/2; on 10th: recall 0.92 vs E8 0.91, false/h 1.7 vs E8 1.7
- seg: picked on 10th -> mask, bottom 1/2; on bicentennial: recall 0.87 vs E8 0.89, false/h 2.0 vs E8 2.5
- seg: picked on bicentennial -> mask, bottom 1/2; on 10th: recall 0.91 vs E8 0.91, false/h 1.7 vs E8 1.7

