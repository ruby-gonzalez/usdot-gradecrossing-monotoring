# E18: Fix 3 - stricter standing-still test

E8 detections, old zones, box footprint; only the standing-still test changes. Continuous 3.8 h, scored as E8.

## On-track policy

| Standing-still test | Recall | False/h | Precision | F1 | 10th: recall / false/h | bicentennial: recall / false/h |
|---|---|---|---|---|---|---|
| E8 (IoU >= 0.5) | 0.75 (76/102) | 3.4 | 0.83 | 0.78 | 0.79 / 4.4 | 0.70 / 2.5 |
| 3a: bottom point within 0.1 box-heights | 0.62 (63/102) | 2.7 | 0.88 | 0.72 | 0.67 / 1.1 | 0.57 / 4.1 |
| 3a: bottom point within 0.2 box-heights | 0.65 (66/102) | 2.1 | 0.90 | 0.75 | 0.67 / 0.6 | 0.63 / 3.6 |
| 3a: bottom point within 0.3 box-heights | 0.67 (68/102) | 2.1 | 0.90 | 0.77 | 0.69 / 0.6 | 0.65 / 3.6 |
| 3b: IoU >= 0.6 | 0.74 (75/102) | 2.1 | 0.89 | 0.81 | 0.79 / 1.7 | 0.69 / 2.5 |
| 3b: IoU >= 0.7 | 0.72 (73/102) | 1.6 | 0.91 | 0.80 | 0.75 / 0.6 | 0.69 / 2.5 |
| 3b: IoU >= 0.8 | 0.68 (69/102) | 1.9 | 0.89 | 0.77 | 0.73 / 0.6 | 0.63 / 3.1 |

## Merged policy (on the tracks OR too close)

| Standing-still test | Recall | False/h | Precision | F1 | 10th: recall / false/h | bicentennial: recall / false/h |
|---|---|---|---|---|---|---|
| E8 (IoU >= 0.5) | 0.93 (158/169) | 5.3 | 0.88 | 0.91 | 0.93 / 5.0 | 0.94 / 5.6 |
| 3a: bottom point within 0.1 box-heights | 0.81 (137/169) | 1.6 | 0.97 | 0.88 | 0.77 / 0.6 | 0.84 / 2.5 |
| 3a: bottom point within 0.2 box-heights | 0.83 (141/169) | 2.4 | 0.95 | 0.89 | 0.78 / 1.1 | 0.88 / 3.6 |
| 3a: bottom point within 0.3 box-heights | 0.88 (149/169) | 2.1 | 0.95 | 0.92 | 0.85 / 0.6 | 0.91 / 3.6 |
| 3b: IoU >= 0.6 | 0.92 (155/169) | 2.9 | 0.93 | 0.92 | 0.90 / 3.3 | 0.93 / 2.5 |
| 3b: IoU >= 0.7 | 0.91 (154/169) | 2.1 | 0.95 | 0.93 | 0.89 / 1.1 | 0.93 / 3.1 |
| 3b: IoU >= 0.8 | 0.88 (149/169) | 2.4 | 0.94 | 0.91 | 0.86 / 1.1 | 0.90 / 3.6 |

Audited merged-policy false alarms removed (E15 categories):

- 3a: bottom point within 0.1 box-heights: removes audited false alarms FA Geometry 8/13, FA Standing-still rule 6/6
- 3a: bottom point within 0.2 box-heights: removes audited false alarms FA Geometry 8/13, FA Standing-still rule 6/6
- 3a: bottom point within 0.3 box-heights: removes audited false alarms FA Geometry 6/13, FA Standing-still rule 6/6
- 3b: IoU >= 0.6: removes audited false alarms FA Geometry 6/13, FA Standing-still rule 5/6
- 3b: IoU >= 0.7: removes audited false alarms FA Geometry 6/13, FA Standing-still rule 6/6
- 3b: IoU >= 0.8: removes audited false alarms FA Geometry 6/13, FA Standing-still rule 6/6
