Recordings: 23 (3.77 h); scored clips 554 (on track 117, too close 157, safe 280).

### A. Does the score separate the labelled clips? (AUC; 0.5 = chance, 1 = perfect)

| Method | alarm-worthy vs safe | on-track vs safe | on-track vs too-close | ms per processed frame |
|---|---|---|---|---|
| V-JEPA 2 (E5/E8) | 0.66 | 0.83 | 0.75 |  |
| 1 Pixel difference | 0.72 | 0.87 | 0.76 | 0.4 |
| 2 Occupancy monitor (dwell timers) | 0.68 | 0.74 | 0.62 | 24.7 |
| 3 Dual background (static objects) | 0.61 | 0.67 | 0.60 | 7.8 |
| 5 Hand-crafted patch features | 0.76 | 0.90 | 0.78 | 14.5 |
| 6a ResNet-18 features (ImageNet) | 0.81 | 0.95 | 0.81 | 5.9 |
| 6b DINOv2-small features | 0.78 | 0.95 | 0.80 | 9.6 |
| 7a PatchCore (ResNet-18) | 0.80 | 0.93 | 0.75 | 5.9 |
| 7a2 PatchCore (DINOv2) | 0.74 | 0.91 | 0.76 | 9.6 |
| 7b PaDiM (ResNet-18) | 0.59 | 0.69 | 0.72 | 5.9 |

### A2. As a candidate finder on the continuous video (share of the labelled alarm-worthy events covered)

| Method | recall when <= 10% of the video is flagged | recall when <= 20% is flagged |
|---|---|---|
| V-JEPA 2 (E5/E8) | 0.18 (thr 0.395, 21 candidates/h, 9% flagged) | 0.34 (thr 0.317, 39 candidates/h, 20% flagged) |
| 1 Pixel difference | 0.20 (thr 0.444, 15 candidates/h, 10% flagged) | 0.41 (thr 0.344, 31 candidates/h, 20% flagged) |
| 2 Occupancy monitor (dwell timers) | 0.14 (thr 85.8, 2 candidates/h, 9% flagged) | 0.26 (thr 50.4, 7 candidates/h, 20% flagged) |
| 3 Dual background (static objects) | 0.35 (thr 0.528, 42 candidates/h, 9% flagged) | 0.54 (thr 0.324, 81 candidates/h, 19% flagged) |
| 5 Hand-crafted patch features | 0.18 (thr 0.508, 13 candidates/h, 10% flagged) | 0.36 (thr 0.333, 21 candidates/h, 20% flagged) |
| 6a ResNet-18 features (ImageNet) | 0.14 (thr 0.322, 12 candidates/h, 10% flagged) | 0.37 (thr 0.232, 23 candidates/h, 19% flagged) |
| 6b DINOv2-small features | 0.14 (thr 0.77, 14 candidates/h, 10% flagged) | 0.33 (thr 0.637, 21 candidates/h, 20% flagged) |
| 7a PatchCore (ResNet-18) | 0.18 (thr 2.38, 15 candidates/h, 10% flagged) | 0.35 (thr 1.95, 24 candidates/h, 19% flagged) |
| 7a2 PatchCore (DINOv2) | 0.13 (thr 40.4, 12 candidates/h, 10% flagged) | 0.31 (thr 31.8, 21 candidates/h, 19% flagged) |
| 7b PaDiM (ResNet-18) | 0.14 (thr 140, 14 candidates/h, 9% flagged) | 0.30 (thr 99, 43 candidates/h, 19% flagged) |

### B. As the gate in front of YOLO geometry (merged policy). YOLO alone: recall 0.90, false 2.1/h, precision 0.96

| Method | best false/h keeping recall >= 0.84 | best false/h keeping recall >= 0.90 | threshold set on one site, tested on the other (target recall 0.90) |
|---|---|---|---|
| V-JEPA 2 (E5/E8) | 1.3/h (recall 0.86, precision 0.97) | not reachable | set on 10th, tested on bicentennial: recall 0.87, false 2.0/h |
| 1 Pixel difference | 2.1/h (recall 0.90, precision 0.96) | not reachable | set on 10th, tested on bicentennial: recall 0.89, false 2.5/h |
| 2 Occupancy monitor (dwell timers) | 2.1/h (recall 0.90, precision 0.96) | not reachable | set on 10th, tested on bicentennial: recall 0.89, false 2.5/h |
| 3 Dual background (static objects) | 0.8/h (recall 0.86, precision 0.98) | not reachable | set on 10th, tested on bicentennial: recall 0.89, false 2.5/h |
| 5 Hand-crafted patch features | 1.6/h (recall 0.85, precision 0.97) | not reachable | set on 10th, tested on bicentennial: recall 0.86, false 2.5/h |
| 6a ResNet-18 features (ImageNet) | 1.9/h (recall 0.85, precision 0.96) | not reachable | set on 10th, tested on bicentennial: recall 0.89, false 2.5/h |
| 6b DINOv2-small features | 1.9/h (recall 0.87, precision 0.96) | not reachable | set on 10th, tested on bicentennial: recall 0.89, false 2.5/h |
| 7a PatchCore (ResNet-18) | 1.6/h (recall 0.85, precision 0.97) | not reachable | set on 10th, tested on bicentennial: recall 0.88, false 2.5/h |
| 7a2 PatchCore (DINOv2) | 1.6/h (recall 0.84, precision 0.97) | not reachable | set on 10th, tested on bicentennial: recall 0.87, false 2.5/h |
| 7b PaDiM (ResNet-18) | 1.1/h (recall 0.85, precision 0.98) | not reachable | set on 10th, tested on bicentennial: recall 0.87, false 2.5/h |

Reference: V-JEPA at its E8 threshold (0.25): 72 candidates/h, 31% of the video flagged, recall of events 0.69; as gate recall 0.69, false 0.3/h.
