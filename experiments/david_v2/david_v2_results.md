# E31: David's new pipeline (commit 2ee9872, default settings) on all recordings

## Zone: rail zone only (23 recordings, 3.77 h)

### Track 1 (v4 labels)

| System | Policy | Recall | False alarms / h | Precision | Alerts / h |
|---|---|---|---|---|---|
| David v2, all alerts | merged | 0.84 (231/274) | 36.3 | 0.58 | 128 |
| David v2, vehicle alerts only | merged | 0.75 (205/274) | 30.8 | 0.59 | 113 |
| David v2, debris alerts only | merged | 0.16 (44/274) | 7.2 | 0.59 | 24 |
| E8 YOLO + geometry (reference) | merged | 0.90 (246/274) | 2.1 | 0.96 | 55 |
| David v2, all alerts | on | 0.89 (104/117) | 61.5 | 0.28 | 128 |
| David v2, vehicle alerts only | on | 0.83 (97/117) | 53.3 | 0.28 | 113 |
| David v2, debris alerts only | on | 0.13 (15/117) | 12.7 | 0.27 | 24 |
| E8 YOLO + geometry (reference) | on | 0.73 (85/117) | 3.4 | 0.84 | 22 |

### Track 2 (verified truth, every second)

| System | Occupied seconds found | Clear seconds flagged | Alert time covered | False alert time (min/h) | Alerts / h |
|---|---|---|---|---|---|
| David v2 (occupied = not CLEAR; alert = OCCUPIED_ALERT) | 0.72 | 32% | 57% | 2.0 | 114 |
| YOLO11n box bottoms (reference, from E27) | 0.96 | 6% | 97% | 0.7 | 63 |

## Zone: rail zone + too-close areas (23 recordings, 3.77 h)

### Track 1 (v4 labels)

| System | Policy | Recall | False alarms / h | Precision | Alerts / h |
|---|---|---|---|---|---|
| David v2, all alerts | merged | 0.90 (247/274) | 35.3 | 0.55 | 121 |
| David v2, vehicle alerts only | merged | 0.86 (236/274) | 31.6 | 0.55 | 110 |
| David v2, debris alerts only | merged | 0.11 (31/274) | 5.6 | 0.60 | 20 |
| E8 YOLO + geometry (reference) | merged | 0.90 (246/274) | 2.1 | 0.96 | 55 |
| David v2, all alerts | on | 0.90 (105/117) | 58.1 | 0.26 | 121 |
| David v2, vehicle alerts only | on | 0.85 (99/117) | 53.1 | 0.25 | 110 |
| David v2, debris alerts only | on | 0.13 (15/117) | 9.3 | 0.33 | 20 |
| E8 YOLO + geometry (reference) | on | 0.73 (85/117) | 3.4 | 0.84 | 22 |

### Track 2 (verified truth, every second)

| System | Occupied seconds found | Clear seconds flagged | Alert time covered | False alert time (min/h) | Alerts / h |
|---|---|---|---|---|---|
| David v2 (occupied = not CLEAR; alert = OCCUPIED_ALERT) | 0.85 | 36% | 74% | 2.5 | 102 |
| YOLO11n box bottoms (reference, from E27) | 0.96 | 6% | 97% | 0.7 | 63 |

