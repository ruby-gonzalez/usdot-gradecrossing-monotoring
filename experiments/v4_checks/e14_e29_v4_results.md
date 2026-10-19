# E14 on v4 with the E29 scores (labelled normal)

23 recordings (3.77 h); clips: on track 117, too close 157, safe 280. YOLO + geometry alone: recall 0.90, 2.1 false alarms/h, precision 0.96.

E14 rows (old method, old rail zone only) are copied from `experiments/anomaly/results_all_methods_v4.md`.

| Method | AUC alarm-worthy vs safe | AUC on-track vs safe | AUC on-track vs too close | Gate: best false/h at recall >= 0.84 | Gate: best false/h at recall >= 0.90 | Gate: threshold set on one crossing, tested on the other (target 0.90) |
|---|---|---|---|---|---|---|
| E14: V-JEPA 2 (E5/E8) | 0.66 | 0.83 | 0.75 | 1.3/h (recall 0.86, precision 0.97) | not reachable | set on 10th, tested on bicentennial: recall 0.87, false 2.0/h |
| E14: 6a ResNet-18 features (ImageNet) | 0.81 | 0.95 | 0.81 | 1.9/h (recall 0.85, precision 0.96) | not reachable | set on 10th, tested on bicentennial: recall 0.89, false 2.5/h |
| E29: V-JEPA 2, 40 moments, same video (area) | 0.78 | 0.87 | 0.67 | 0.3/h (recall 0.85, precision 0.99) | not reachable | set on 10th, tested on bicentennial: recall 0.88, false 1.5/h |
| E29: V-JEPA 2, clear normal, other recordings | 0.88 | 0.93 | 0.61 | 0.5/h (recall 0.87, precision 0.99) | not reachable | set on 10th, tested on bicentennial: recall 0.87, false 1.0/h |
| E29: V-JEPA 2, clear + traffic bank | 0.89 | 0.94 | 0.62 | 0.5/h (recall 0.87, precision 0.99) | not reachable | set on 10th, tested on bicentennial: recall 0.88, false 1.0/h |
| E29: V-JEPA 2, classifier (labelled seconds) | 0.92 | 0.96 | 0.74 | 0.0/h (recall 0.86, precision 1.00) | not reachable | set on 10th, tested on bicentennial: recall 0.88, false 2.0/h |
| E29: ResNet-18, 40 moments, same video (area) | 0.91 | 0.96 | 0.68 | 0.5/h (recall 0.87, precision 0.99) | not reachable | set on 10th, tested on bicentennial: recall 0.89, false 1.5/h |
| E29: ResNet-18, clear normal, other recordings | 0.93 | 0.96 | 0.64 | 0.3/h (recall 0.87, precision 0.99) | not reachable | set on 10th, tested on bicentennial: recall 0.87, false 0.5/h |
| E29: ResNet-18, clear + traffic bank | 0.89 | 0.91 | 0.56 | 0.0/h (recall 0.85, precision 1.00) | not reachable | set on 10th, tested on bicentennial: recall 0.88, false 1.5/h |
| E29: ResNet-18, classifier (labelled seconds) | 0.91 | 0.96 | 0.70 | 0.0/h (recall 0.87, precision 1.00) | not reachable | set on 10th, tested on bicentennial: recall 0.87, false 1.0/h |
