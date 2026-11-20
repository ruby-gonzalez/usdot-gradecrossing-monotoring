# Scoring report — optflow pipeline (data_v4 unclipped)

**Segments:** 557  (ALARM=275, CLEAR=282)

## Overall

| TP | TN | FP | FN | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| 234 | 118 | 164 | 41 | 63.20% | 58.79% | 85.09% | 0.6954 |

## Per recording

| Recording | Site | TP | TN | FP | FN | Rec | F1 |
|---|---|---|---|---|---|---|---|
| 10th_DSCF0270 | 10th | 6 | 6 | 13 | 0 | 100.0% | 0.480 |
| 10th_DSCF0302 | 10th | 11 | 8 | 11 | 1 | 91.7% | 0.647 |
| 10th_DSCF0304 | 10th | 4 | 4 | 4 | 1 | 80.0% | 0.615 |
| 10th_DSCF0311 | 10th | 7 | 7 | 18 | 1 | 87.5% | 0.424 |
| 10th_DSCF0315 | 10th | 10 | 6 | 6 | 3 | 76.9% | 0.690 |
| 10th_DSCF0320 | 10th | 9 | 1 | 6 | 1 | 90.0% | 0.720 |
| 10th_DSCF0344 | 10th | 13 | 2 | 9 | 0 | 100.0% | 0.743 |
| 10th_DSCF0348 | 10th | 7 | 7 | 2 | 13 | 35.0% | 0.483 |
| 10th_DSCF0373 | 10th | 10 | 6 | 9 | 0 | 100.0% | 0.690 |
| 10th_DSCF0375 | 10th | 14 | 5 | 8 | 1 | 93.3% | 0.757 |
| 10th_DSCF0390 | 10th | 6 | 4 | 16 | 0 | 100.0% | 0.429 |
| bicentennial_DSCF0009 | bicentennial | 7 | 2 | 4 | 1 | 87.5% | 0.737 |
| bicentennial_DSCF0015 | bicentennial | 5 | 10 | 6 | 0 | 100.0% | 0.625 |
| bicentennial_DSCF0017 | bicentennial | 16 | 2 | 1 | 5 | 76.2% | 0.842 |
| bicentennial_DSCF0022 | bicentennial | 16 | 7 | 1 | 2 | 88.9% | 0.914 |
| bicentennial_DSCF0053 | bicentennial | 5 | 7 | 6 | 0 | 100.0% | 0.625 |
| bicentennial_DSCF0064 | bicentennial | 11 | 5 | 12 | 0 | 100.0% | 0.647 |
| bicentennial_DSCF0066 | bicentennial | 14 | 4 | 9 | 0 | 100.0% | 0.757 |
| bicentennial_DSCF0069 | bicentennial | 12 | 6 | 8 | 0 | 100.0% | 0.750 |
| bicentennial_DSCF0350 | bicentennial | 5 | 4 | 10 | 0 | 100.0% | 0.500 |
| bicentennial_DSCF0383 | bicentennial | 14 | 3 | 2 | 3 | 82.3% | 0.849 |
| bicentennial_DSCF0384 | bicentennial | 16 | 9 | 3 | 5 | 76.2% | 0.800 |
| bicentennial_DSCF0385 | bicentennial | 16 | 3 | 0 | 4 | 80.0% | 0.889 |

## Scoring parameters

- Pipeline: **optflow**
- Dwell frames: 120
- Tolerance: ±2.0 s
- flow_eps: 0.5
- open_kernel: 0

## Scoring rules

- **ALARM**: TP if any alarm interval overlaps [event_start_s − 2.0, event_end_s + 2.0]
- **CLEAR**: FP if any alarm interval overlaps [event_start_s, event_end_s]
- Segments scored independently (overlapping windows double-count).