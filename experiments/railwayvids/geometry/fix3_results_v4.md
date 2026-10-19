# E18: Fix 3 - stricter standing-still test

E8 detections, old zones, box footprint; only the standing-still test changes. Continuous 3.8 h, scored as E8.

## On-track policy

| Standing-still test | Recall | False/h | Precision | F1 | 10th: recall / false/h | bicentennial: recall / false/h |
|---|---|---|---|---|---|---|
| E8 (IoU >= 0.5) | 0.73 (85/117) | 3.4 | 0.84 | 0.78 | 0.76 / 4.4 | 0.69 / 2.5 |
| 3a: bottom point within 0.1 box-heights | 0.56 (65/117) | 2.4 | 0.89 | 0.68 | 0.58 / 1.1 | 0.53 / 3.6 |
| 3a: bottom point within 0.2 box-heights | 0.61 (71/117) | 1.9 | 0.92 | 0.73 | 0.58 / 0.6 | 0.63 / 3.1 |
| 3a: bottom point within 0.3 box-heights | 0.62 (73/117) | 2.1 | 0.90 | 0.74 | 0.60 / 1.1 | 0.65 / 3.1 |
| 3b: IoU >= 0.6 | 0.69 (81/117) | 2.4 | 0.88 | 0.77 | 0.71 / 2.8 | 0.68 / 2.0 |
| 3b: IoU >= 0.7 | 0.67 (78/117) | 1.9 | 0.90 | 0.77 | 0.65 / 1.7 | 0.68 / 2.0 |
| 3b: IoU >= 0.8 | 0.63 (74/117) | 1.6 | 0.91 | 0.75 | 0.64 / 1.1 | 0.63 / 2.0 |

## Merged policy (on the tracks OR too close)

| Standing-still test | Recall | False/h | Precision | F1 | 10th: recall / false/h | bicentennial: recall / false/h |
|---|---|---|---|---|---|---|
| E8 (IoU >= 0.5) | 0.90 (246/274) | 2.1 | 0.96 | 0.93 | 0.91 / 1.7 | 0.89 / 2.5 |
| 3a: bottom point within 0.1 box-heights | 0.71 (195/274) | 0.3 | 1.00 | 0.83 | 0.68 / 0.0 | 0.74 / 0.5 |
| 3a: bottom point within 0.2 box-heights | 0.76 (207/274) | 0.3 | 1.00 | 0.86 | 0.72 / 0.0 | 0.78 / 0.5 |
| 3a: bottom point within 0.3 box-heights | 0.82 (226/274) | 0.3 | 1.00 | 0.90 | 0.79 / 0.0 | 0.85 / 0.5 |
| 3b: IoU >= 0.6 | 0.87 (238/274) | 0.8 | 0.98 | 0.92 | 0.88 / 1.1 | 0.86 / 0.5 |
| 3b: IoU >= 0.7 | 0.85 (232/274) | 0.8 | 0.98 | 0.91 | 0.84 / 0.6 | 0.85 / 1.0 |
| 3b: IoU >= 0.8 | 0.82 (226/274) | 0.5 | 0.99 | 0.90 | 0.81 / 0.0 | 0.83 / 1.0 |

Audited merged-policy false alarms removed (E15 categories):

- 3a: bottom point within 0.1 box-heights: removes audited false alarms FA Geometry 8/13, FA Standing-still rule 6/6
- 3a: bottom point within 0.2 box-heights: removes audited false alarms FA Geometry 8/13, FA Standing-still rule 6/6
- 3a: bottom point within 0.3 box-heights: removes audited false alarms FA Geometry 6/13, FA Standing-still rule 6/6
- 3b: IoU >= 0.6: removes audited false alarms FA Geometry 6/13, FA Standing-still rule 5/6
- 3b: IoU >= 0.7: removes audited false alarms FA Geometry 6/13, FA Standing-still rule 6/6
- 3b: IoU >= 0.8: removes audited false alarms FA Geometry 6/13, FA Standing-still rule 6/6
