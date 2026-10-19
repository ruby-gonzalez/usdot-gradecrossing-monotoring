# E30: the labelled-normal scores as a gate on YOLO + geometry, and as a finder of new events

Labels: `railway_crossing_stops_v4`.

YOLO + geometry (E8 rule) alone, railway_crossing_stops_v4: recall 0.90 (246/274), 2.1 false alarms/h, precision 0.96.

## A. Gate: keep a YOLO alarm only if the score agrees

Threshold set on one crossing (keeps 95% of the alarm-worthy segments YOLO catches there), applied to the other; both test crossings added up.

| Gate | Recall | False alarms / h | Precision | Alarms removed |
|---|---|---|---|---|
| none (YOLO + geometry) | 0.90 (246/274) | 2.1 | 0.96 | 0 |
| old normal (V-JEPA) | 0.79 (216/274) | 0.8 | 0.98 | 36 of 209 |
| clear normal (V-JEPA) | 0.76 (209/274) | 0.3 | 0.99 | 38 of 209 |
| clear + traffic bank (V-JEPA) | 0.85 (234/274) | 0.8 | 0.98 | 19 of 209 |
| classifier (V-JEPA) | 0.84 (230/274) | 0.0 | 1.00 | 25 of 209 |
| old normal (ResNet-18) | 0.76 (208/274) | 0.0 | 1.00 | 43 of 209 |
| clear normal (ResNet-18) | 0.77 (210/274) | 0.0 | 1.00 | 39 of 209 |
| clear + traffic bank (ResNet-18) | 0.86 (237/274) | 0.3 | 0.99 | 19 of 209 |
| classifier (ResNet-18) | 0.84 (230/274) | 0.0 | 1.00 | 23 of 209 |

For comparison on the old v2 labels (E8): the old V-JEPA gate gave recall 0.84 at 1.3 false alarms/h (YOLO alone 0.93 at 5.3).

