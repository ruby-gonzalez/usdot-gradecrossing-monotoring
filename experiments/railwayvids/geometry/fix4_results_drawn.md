# E37: wheels as the footprint, detections detections.json

1362 stops near the zone, 3 crops each. Stops with at least one wheel kept: score >= 0.25: 1275 (94%, median 2 wheels), score >= 0.30: 1198 (88%, median 1 wheels), score >= 0.35: 860 (63%, median 1 wheels). Other stops keep the E8 box footprint. Scored exactly as E8 / E16 (v4 labels, 3.8 h).

## On-track policy (alarm only on the tracks)

| Footprint | Recall | False/h | Precision | F1 | 10th: recall / false/h | bicentennial: recall / false/h |
|---|---|---|---|---|---|---|
| box (E8) | 0.72 (84/117) | 2.7 | 0.88 | 0.79 | 0.78 / 3.3 | 0.66 / 2.0 |
| wheels, score >= 0.25 (box if none) | 0.57 (67/117) | 1.9 | 0.89 | 0.70 | 0.62 / 2.2 | 0.53 / 1.5 |
| wheels, score >= 0.30 (box if none) | 0.54 (63/117) | 1.9 | 0.88 | 0.67 | 0.62 / 2.2 | 0.47 / 1.5 |
| wheels, score >= 0.35 (box if none) | 0.44 (51/117) | 1.6 | 0.88 | 0.58 | 0.47 / 1.7 | 0.40 / 1.5 |
| wheels or box, score >= 0.25 | 0.74 (87/117) | 2.9 | 0.87 | 0.80 | 0.78 / 3.9 | 0.71 / 2.0 |
| wheels or box, score >= 0.30 | 0.73 (85/117) | 2.9 | 0.87 | 0.79 | 0.78 / 3.9 | 0.68 / 2.0 |
| wheels or box, score >= 0.35 | 0.73 (85/117) | 2.7 | 0.88 | 0.79 | 0.78 / 3.3 | 0.68 / 2.0 |

## Merged policy (on the tracks or too close)

| Footprint | Recall | False/h | Precision | F1 | 10th: recall / false/h | bicentennial: recall / false/h |
|---|---|---|---|---|---|---|
| box (E8) | 0.91 (248/274) | 3.2 | 0.94 | 0.92 | 0.91 / 2.8 | 0.90 / 3.6 |
| wheels, score >= 0.25 (box if none) | 0.87 (238/274) | 1.3 | 0.97 | 0.92 | 0.83 / 1.1 | 0.90 / 1.5 |
| wheels, score >= 0.30 (box if none) | 0.88 (241/274) | 1.3 | 0.97 | 0.92 | 0.85 / 1.1 | 0.90 / 1.5 |
| wheels, score >= 0.35 (box if none) | 0.82 (225/274) | 1.9 | 0.96 | 0.89 | 0.71 / 1.7 | 0.90 / 2.0 |
| wheels or box, score >= 0.25 | 0.92 (252/274) | 3.2 | 0.94 | 0.93 | 0.94 / 2.8 | 0.90 / 3.6 |
| wheels or box, score >= 0.30 | 0.92 (252/274) | 3.2 | 0.94 | 0.93 | 0.94 / 2.8 | 0.90 / 3.6 |
| wheels or box, score >= 0.35 | 0.91 (250/274) | 3.2 | 0.94 | 0.93 | 0.92 / 2.8 | 0.90 / 3.6 |

