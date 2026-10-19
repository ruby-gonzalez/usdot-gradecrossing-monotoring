Recordings: 13 (2.10 h); scored clips 158 (on track 53, too close 30, safe 75).

### A. Does the score separate the labelled clips? (AUC; 0.5 = chance, 1 = perfect)

| Method | alarm-worthy vs safe | on-track vs safe | on-track vs too-close | ms per processed frame |
|---|---|---|---|---|
| V-JEPA 2 (E5/E8) | 0.64 | 0.74 | 0.75 |  |
| 1 Pixel difference | 0.63 | 0.72 | 0.73 | 0.5 |
| 2 Occupancy monitor (dwell timers) | 0.72 | 0.78 | 0.67 | 25.4 |
| 3 Dual background (static objects) | 0.51 | 0.53 | 0.54 | 7.8 |
| 4 SuBSENSE foreground | 0.67 | 0.75 | 0.71 | 1.9 |
| 5 Hand-crafted patch features | 0.69 | 0.76 | 0.69 | 15.2 |
| 6a ResNet-18 features (ImageNet) | 0.83 | 0.95 | 0.84 | 5.8 |

### A2. As a candidate finder on the continuous video (share of the labelled alarm-worthy events covered)

| Method | recall when <= 10% of the video is flagged | recall when <= 20% is flagged |
|---|---|---|
| V-JEPA 2 (E5/E8) | 0.35 (thr 0.361, 23 candidates/h, 10% flagged) | 0.66 (thr 0.279, 47 candidates/h, 19% flagged) |
| 1 Pixel difference | 0.34 (thr 0.431, 15 candidates/h, 10% flagged) | 0.53 (thr 0.278, 45 candidates/h, 19% flagged) |
| 2 Occupancy monitor (dwell timers) | 0.13 (thr 76.5, 2 candidates/h, 10% flagged) | 0.23 (thr 43.3, 7 candidates/h, 20% flagged) |
| 3 Dual background (static objects) | 0.35 (thr 0.43, 44 candidates/h, 9% flagged) | 0.58 (thr 0.284, 91 candidates/h, 20% flagged) |
| 4 SuBSENSE foreground | 0.43 (thr 0.804, 24 candidates/h, 10% flagged) | 0.67 (thr 0.52, 59 candidates/h, 20% flagged) |
| 5 Hand-crafted patch features | 0.30 (thr 0.485, 13 candidates/h, 9% flagged) | 0.47 (thr 0.245, 26 candidates/h, 18% flagged) |
| 6a ResNet-18 features (ImageNet) | 0.24 (thr 0.281, 13 candidates/h, 10% flagged) | 0.65 (thr 0.134, 23 candidates/h, 19% flagged) |

### B. As the gate in front of YOLO geometry (merged policy). YOLO alone: recall 0.94, false 5.7/h, precision 0.87

| Method | best false/h keeping recall >= 0.84 | best false/h keeping recall >= 0.90 | threshold set on one site, tested on the other (target recall 0.90) |
|---|---|---|---|
| V-JEPA 2 (E5/E8) | 3.8/h (recall 0.90, precision 0.90) | 3.8/h (recall 0.90, precision 0.90) | set on 10th, tested on bicentennial: recall 1.00, false 6.2/h; set on bicentennial, tested on 10th: recall 0.59, false 0.6/h |
| 1 Pixel difference | 4.8/h (recall 0.86, precision 0.87) | 5.7/h (recall 0.94, precision 0.87) | set on 10th, tested on bicentennial: recall 1.00, false 9.3/h; set on bicentennial, tested on 10th: recall 0.27, false 0.6/h |
| 2 Occupancy monitor (dwell timers) | 3.8/h (recall 0.86, precision 0.90) | 5.7/h (recall 0.94, precision 0.87) | set on 10th, tested on bicentennial: recall 1.00, false 9.3/h; set on bicentennial, tested on 10th: recall 0.73, false 1.7/h |
| 3 Dual background (static objects) | 3.8/h (recall 0.86, precision 0.90) | 4.3/h (recall 0.92, precision 0.89) | set on 10th, tested on bicentennial: recall 1.00, false 9.3/h; set on bicentennial, tested on 10th: recall 0.25, false 0.6/h |
| 4 SuBSENSE foreground | 2.9/h (recall 0.88, precision 0.92) | 5.2/h (recall 0.90, precision 0.87) | set on 10th, tested on bicentennial: recall 1.00, false 9.3/h; set on bicentennial, tested on 10th: recall 0.30, false 0.0/h |
| 5 Hand-crafted patch features | 4.8/h (recall 0.84, precision 0.87) | 5.2/h (recall 0.92, precision 0.87) | set on 10th, tested on bicentennial: recall 1.00, false 9.3/h; set on bicentennial, tested on 10th: recall 0.25, false 0.0/h |
| 6a ResNet-18 features (ImageNet) | 2.9/h (recall 0.84, precision 0.92) | 3.8/h (recall 0.90, precision 0.90) | set on 10th, tested on bicentennial: recall 1.00, false 9.3/h; set on bicentennial, tested on 10th: recall 0.47, false 0.0/h |

Reference: V-JEPA at its E8 threshold (0.25): 65 candidates/h, 24% of the video flagged, recall of events 0.87; as gate recall 0.77, false 1.0/h.
