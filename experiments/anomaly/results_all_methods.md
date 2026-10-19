Recordings: 23 (3.77 h); scored clips 290 (on track 102, too close 67, safe 121).

### A. Does the score separate the labelled clips? (AUC; 0.5 = chance, 1 = perfect)

| Method | alarm-worthy vs safe | on-track vs safe | on-track vs too-close | ms per processed frame |
|---|---|---|---|---|
| V-JEPA 2 (E5/E8) | 0.69 | 0.75 | 0.63 |  |
| 1 Pixel difference | 0.75 | 0.83 | 0.71 | 0.4 |
| 2 Occupancy monitor (dwell timers) | 0.74 | 0.76 | 0.50 | 24.7 |
| 3 Dual background (static objects) | 0.60 | 0.61 | 0.52 | 7.8 |
| 5 Hand-crafted patch features | 0.81 | 0.87 | 0.69 | 14.5 |
| 6a ResNet-18 features (ImageNet) | 0.88 | 0.95 | 0.72 | 5.9 |
| 6b DINOv2-small features | 0.85 | 0.93 | 0.71 | 9.6 |
| 7a PatchCore (ResNet-18) | 0.87 | 0.94 | 0.63 | 5.9 |
| 7a2 PatchCore (DINOv2) | 0.81 | 0.88 | 0.64 | 9.6 |
| 7b PaDiM (ResNet-18) | 0.58 | 0.61 | 0.60 | 5.9 |

### A2. As a candidate finder on the continuous video (share of the labelled alarm-worthy events covered)

| Method | recall when <= 10% of the video is flagged | recall when <= 20% is flagged |
|---|---|---|
| V-JEPA 2 (E5/E8) | 0.28 (thr 0.395, 21 candidates/h, 9% flagged) | 0.51 (thr 0.317, 39 candidates/h, 20% flagged) |
| 1 Pixel difference | 0.28 (thr 0.444, 15 candidates/h, 10% flagged) | 0.53 (thr 0.344, 31 candidates/h, 20% flagged) |
| 2 Occupancy monitor (dwell timers) | 0.16 (thr 85.8, 2 candidates/h, 9% flagged) | 0.30 (thr 50.4, 7 candidates/h, 20% flagged) |
| 3 Dual background (static objects) | 0.44 (thr 0.528, 42 candidates/h, 9% flagged) | 0.62 (thr 0.324, 81 candidates/h, 19% flagged) |
| 5 Hand-crafted patch features | 0.27 (thr 0.508, 13 candidates/h, 10% flagged) | 0.51 (thr 0.333, 21 candidates/h, 20% flagged) |
| 6a ResNet-18 features (ImageNet) | 0.22 (thr 0.322, 12 candidates/h, 10% flagged) | 0.54 (thr 0.232, 23 candidates/h, 19% flagged) |
| 6b DINOv2-small features | 0.21 (thr 0.77, 14 candidates/h, 10% flagged) | 0.50 (thr 0.637, 21 candidates/h, 20% flagged) |
| 7a PatchCore (ResNet-18) | 0.28 (thr 2.38, 15 candidates/h, 10% flagged) | 0.53 (thr 1.95, 24 candidates/h, 19% flagged) |
| 7a2 PatchCore (DINOv2) | 0.20 (thr 40.4, 12 candidates/h, 10% flagged) | 0.47 (thr 31.8, 21 candidates/h, 19% flagged) |
| 7b PaDiM (ResNet-18) | 0.19 (thr 140, 14 candidates/h, 9% flagged) | 0.40 (thr 99, 43 candidates/h, 19% flagged) |

### B. As the gate in front of YOLO geometry (merged policy). YOLO alone: recall 0.93, false 5.3/h, precision 0.88

| Method | best false/h keeping recall >= 0.84 | best false/h keeping recall >= 0.90 | threshold set on one site, tested on the other (target recall 0.90) |
|---|---|---|---|
| V-JEPA 2 (E5/E8) | 1.3/h (recall 0.85, precision 0.96) | 3.2/h (recall 0.92, precision 0.92) | set on 10th, tested on bicentennial: recall 0.94, false 4.1/h; set on bicentennial, tested on 10th: recall 0.66, false 0.6/h |
| 1 Pixel difference | 2.4/h (recall 0.85, precision 0.93) | 4.8/h (recall 0.91, precision 0.89) | set on 10th, tested on bicentennial: recall 0.94, false 5.1/h; set on bicentennial, tested on 10th: recall 0.73, false 2.2/h |
| 2 Occupancy monitor (dwell timers) | 2.7/h (recall 0.84, precision 0.92) | 5.3/h (recall 0.93, precision 0.88) | set on 10th, tested on bicentennial: recall 0.94, false 5.6/h; set on bicentennial, tested on 10th: recall 0.93, false 5.0/h |
| 3 Dual background (static objects) | 3.4/h (recall 0.89, precision 0.91) | 3.7/h (recall 0.92, precision 0.91) | set on 10th, tested on bicentennial: recall 0.94, false 4.6/h; set on bicentennial, tested on 10th: recall 0.70, false 2.8/h |
| 5 Hand-crafted patch features | 2.4/h (recall 0.86, precision 0.94) | 4.2/h (recall 0.92, precision 0.90) | set on 10th, tested on bicentennial: recall 0.93, false 4.1/h; set on bicentennial, tested on 10th: recall 0.79, false 3.3/h |
| 6a ResNet-18 features (ImageNet) | 0.5/h (recall 0.84, precision 0.98) | 4.0/h (recall 0.92, precision 0.90) | set on 10th, tested on bicentennial: recall 0.94, false 5.1/h; set on bicentennial, tested on 10th: recall 0.62, false 0.0/h |
| 6b DINOv2-small features | 2.1/h (recall 0.84, precision 0.94) | 3.4/h (recall 0.91, precision 0.92) | set on 10th, tested on bicentennial: recall 0.94, false 4.6/h; set on bicentennial, tested on 10th: recall 0.68, false 2.2/h |
| 7a PatchCore (ResNet-18) | 2.1/h (recall 0.84, precision 0.94) | 3.2/h (recall 0.91, precision 0.92) | set on 10th, tested on bicentennial: recall 0.94, false 4.6/h; set on bicentennial, tested on 10th: recall 0.71, false 1.7/h |
| 7a2 PatchCore (DINOv2) | 1.9/h (recall 0.86, precision 0.95) | 3.4/h (recall 0.91, precision 0.92) | set on 10th, tested on bicentennial: recall 0.93, false 4.6/h; set on bicentennial, tested on 10th: recall 0.66, false 1.1/h |
| 7b PaDiM (ResNet-18) | 2.7/h (recall 0.84, precision 0.93) | 3.7/h (recall 0.91, precision 0.91) | set on 10th, tested on bicentennial: recall 0.94, false 4.6/h; set on bicentennial, tested on 10th: recall 0.82, false 3.9/h |

Reference: V-JEPA at its E8 threshold (0.25): 72 candidates/h, 31% of the video flagged, recall of events 0.92; as gate recall 0.84, false 1.3/h.
