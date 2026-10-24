# E37: wheels as the footprint, detections detections_yolo.json

1362 stops near the zone, 3 crops each. Stops with at least one wheel kept: score >= 0.25: 1176 (86%, median 2 wheels), score >= 0.40: 1065 (78%, median 2 wheels), score >= 0.55: 913 (67%, median 1 wheels). Other stops keep the E8 box footprint. Scored exactly as E8 / E16 (v4 labels, 3.8 h).

## On-track policy (alarm only on the tracks)

| Footprint | Recall | False/h | Precision | F1 | 10th: recall / false/h | bicentennial: recall / false/h |
|---|---|---|---|---|---|---|
| box (E8) | 0.72 (84/117) | 2.7 | 0.88 | 0.79 | 0.78 / 3.3 | 0.66 / 2.0 |
| wheels, score >= 0.25 (box if none) | 0.63 (74/117) | 1.6 | 0.91 | 0.75 | 0.62 / 2.2 | 0.65 / 1.0 |
| wheels, score >= 0.40 (box if none) | 0.63 (74/117) | 1.6 | 0.91 | 0.75 | 0.62 / 2.2 | 0.65 / 1.0 |
| wheels, score >= 0.55 (box if none) | 0.64 (75/117) | 1.6 | 0.91 | 0.75 | 0.62 / 2.2 | 0.66 / 1.0 |
| wheels or box, score >= 0.25 | 0.74 (87/117) | 2.9 | 0.88 | 0.80 | 0.78 / 3.9 | 0.71 / 2.0 |
| wheels or box, score >= 0.40 | 0.74 (87/117) | 2.9 | 0.88 | 0.80 | 0.78 / 3.9 | 0.71 / 2.0 |
| wheels or box, score >= 0.55 | 0.74 (87/117) | 2.9 | 0.87 | 0.80 | 0.78 / 3.9 | 0.71 / 2.0 |

## Merged policy (on the tracks or too close)

| Footprint | Recall | False/h | Precision | F1 | 10th: recall / false/h | bicentennial: recall / false/h |
|---|---|---|---|---|---|---|
| box (E8) | 0.91 (248/274) | 3.2 | 0.94 | 0.92 | 0.91 / 2.8 | 0.90 / 3.6 |
| wheels, score >= 0.25 (box if none) | 0.88 (241/274) | 1.3 | 0.97 | 0.92 | 0.85 / 1.1 | 0.90 / 1.5 |
| wheels, score >= 0.40 (box if none) | 0.88 (241/274) | 1.3 | 0.97 | 0.92 | 0.85 / 1.1 | 0.90 / 1.5 |
| wheels, score >= 0.55 (box if none) | 0.88 (241/274) | 1.3 | 0.97 | 0.92 | 0.85 / 1.1 | 0.90 / 1.5 |
| wheels or box, score >= 0.25 | 0.92 (252/274) | 3.2 | 0.94 | 0.93 | 0.94 / 2.8 | 0.90 / 3.6 |
| wheels or box, score >= 0.40 | 0.92 (252/274) | 3.2 | 0.94 | 0.93 | 0.94 / 2.8 | 0.90 / 3.6 |
| wheels or box, score >= 0.55 | 0.92 (252/274) | 3.2 | 0.94 | 0.93 | 0.94 / 2.8 | 0.90 / 3.6 |

