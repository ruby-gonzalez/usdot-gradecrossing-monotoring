# Track 2: crossing OCCUPIED, against hand labels

599 labelled seconds (occupied 417, clear 182; 1 unsure left out) in 6 windows of 100 s (10th: day, dusk, night; bicentennial: day x2, night). Area = rail zone + too-close areas.

Truth alert (occupied >= 3 s, gaps <= 2 s): 404 s in alert, 195 s not; 13 alert episodes. A method that always says 'occupied' would get frame recall 1.00 and flag 100% of clear seconds.

## Fixed-rule methods

| Method | Frame recall | Frame precision | Clear seconds flagged | Alert time covered | Alert time when truth is not alerting | Alert episodes caught | Median latency |
|---|---|---|---|---|---|---|---|
| yolo_foot | 0.92 | 0.91 | 22% | 89% | 22% | 100% (13) | 0 s |
| yolo_foot5 | 0.92 | 0.95 | 12% | 89% | 7% | 100% (13) | 0 s |
| yolo_box | 0.92 | 0.91 | 22% | 89% | 22% | 100% (13) | 0 s |
| seg_mask | 0.98 | 0.98 | 4% | 99% | 1% | 100% (13) | 0 s |
| track1_stop | 0.37 | 1.00 | 0% | 36% | 0% | 38% (13) | 0 s |

## Score methods (threshold needed)

AUC = how well the score ranks occupied above clear seconds (0.5 = chance). 'Cross-site' = threshold giving frame recall >= 0.95 on one crossing, applied to the other.

| Method | n | AUC | Cross-site: frame recall / clear flagged (set on 10th -> bic; bic -> 10th) | Best threshold: alert time covered / false alert time |
|---|---|---|---|---|
| seg_mask (pixels) | 599 | 0.99 | 0.98 / 6%; 0.47 / 0% | 99% / 1% |
| occ_cells | 599 | 0.88 | 1.00 / 100%; 0.84 / 15% | 75% / 9% |
| pixel | 599 | 0.83 | 1.00 / 100%; 0.69 / 41% | 69% / 12% |
| resnet | 599 | 0.85 | 1.00 / 100%; 0.65 / 30% | 74% / 12% |
| vjepa | 599 | 0.91 | 1.00 / 100%; 0.78 / 13% | 82% / 6% |
| subsense | 299 | 0.87 | —; — | 30% / 12% |

