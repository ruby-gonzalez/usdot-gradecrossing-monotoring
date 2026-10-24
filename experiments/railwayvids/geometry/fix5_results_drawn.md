# E36: 3D boxes from the camera geometry, footprint = the box's bottom face

1361 stops fitted; median IoU of the projected box with the YOLO box 0.69; 84% with wheels used. Scored exactly as E8 / E16 (v4 labels, 3.8 h).

## On-track policy (alarm only on the tracks)

| Footprint | Recall | False/h | Precision | F1 | 10th: recall / false/h | bicentennial: recall / false/h |
|---|---|---|---|---|---|---|
| box (E8) | 0.72 (84/117) | 2.7 | 0.88 | 0.79 | 0.78 / 3.3 | 0.66 / 2.0 |
| 3D box, image rule | 0.67 (78/117) | 3.2 | 0.85 | 0.75 | 0.64 / 2.8 | 0.69 / 3.6 |
| 3D box, metric rule, too close <= 0.5 m | 0.65 (76/117) | 3.4 | 0.83 | 0.73 | 0.64 / 2.8 | 0.66 / 4.1 |
| 3D box, metric rule, too close <= 1.0 m | 0.65 (76/117) | 3.4 | 0.83 | 0.73 | 0.64 / 2.8 | 0.66 / 4.1 |
| 3D box, metric rule, too close <= 2.0 m | 0.65 (76/117) | 3.4 | 0.83 | 0.73 | 0.64 / 2.8 | 0.66 / 4.1 |
| 3D box image rule, or box | 0.76 (89/117) | 3.7 | 0.84 | 0.80 | 0.78 / 3.3 | 0.74 / 4.1 |
| 3D box metric <= 0.5 m, or box | 0.75 (88/117) | 4.0 | 0.83 | 0.79 | 0.78 / 3.3 | 0.73 / 4.6 |
| 3D box metric <= 1.0 m, or box | 0.75 (88/117) | 4.0 | 0.83 | 0.79 | 0.78 / 3.3 | 0.73 / 4.6 |
| 3D box metric <= 2.0 m, or box | 0.75 (88/117) | 4.0 | 0.83 | 0.79 | 0.78 / 3.3 | 0.73 / 4.6 |

## Merged policy (on the tracks or too close)

| Footprint | Recall | False/h | Precision | F1 | 10th: recall / false/h | bicentennial: recall / false/h |
|---|---|---|---|---|---|---|
| box (E8) | 0.91 (248/274) | 3.2 | 0.94 | 0.92 | 0.91 / 2.8 | 0.90 / 3.6 |
| 3D box, image rule | 0.86 (235/274) | 2.4 | 0.95 | 0.90 | 0.80 / 1.7 | 0.90 / 3.1 |
| 3D box, metric rule, too close <= 0.5 m | 0.49 (134/274) | 1.6 | 0.95 | 0.65 | 0.53 / 1.7 | 0.46 / 1.5 |
| 3D box, metric rule, too close <= 1.0 m | 0.59 (163/274) | 1.6 | 0.96 | 0.73 | 0.60 / 1.7 | 0.59 / 1.5 |
| 3D box, metric rule, too close <= 2.0 m | 0.81 (222/274) | 2.7 | 0.95 | 0.87 | 0.90 / 2.8 | 0.75 / 2.5 |
| 3D box image rule, or box | 0.91 (248/274) | 3.2 | 0.94 | 0.92 | 0.91 / 2.8 | 0.90 / 3.6 |
| 3D box metric <= 0.5 m, or box | 0.91 (248/274) | 3.2 | 0.94 | 0.92 | 0.91 / 2.8 | 0.90 / 3.6 |
| 3D box metric <= 1.0 m, or box | 0.91 (248/274) | 3.2 | 0.94 | 0.92 | 0.91 / 2.8 | 0.90 / 3.6 |
| 3D box metric <= 2.0 m, or box | 0.92 (252/274) | 3.7 | 0.93 | 0.93 | 0.94 / 3.9 | 0.90 / 3.6 |

