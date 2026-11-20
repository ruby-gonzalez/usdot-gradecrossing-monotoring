# Scoring report — blob pipeline (data_v4 unclipped)

**Segments:** 557  (ALARM=275, CLEAR=282)

## Overall

| TP | TN | FP | FN | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| 0 | 282 | 0 | 275 | 50.63% | 0.00% | 0.00% | 0.0000 |

## Per recording

| Recording | Site | TP | TN | FP | FN | Rec | F1 |
|---|---|---|---|---|---|---|---|
| 10th_DSCF0270 | 10th | 0 | 19 | 0 | 6 | 0.0% | 0.000 |
| 10th_DSCF0302 | 10th | 0 | 19 | 0 | 12 | 0.0% | 0.000 |
| 10th_DSCF0304 | 10th | 0 | 8 | 0 | 5 | 0.0% | 0.000 |
| 10th_DSCF0311 | 10th | 0 | 25 | 0 | 8 | 0.0% | 0.000 |
| 10th_DSCF0315 | 10th | 0 | 12 | 0 | 13 | 0.0% | 0.000 |
| 10th_DSCF0320 | 10th | 0 | 7 | 0 | 10 | 0.0% | 0.000 |
| 10th_DSCF0344 | 10th | 0 | 11 | 0 | 13 | 0.0% | 0.000 |
| 10th_DSCF0348 | 10th | 0 | 9 | 0 | 20 | 0.0% | 0.000 |
| 10th_DSCF0373 | 10th | 0 | 15 | 0 | 10 | 0.0% | 0.000 |
| 10th_DSCF0375 | 10th | 0 | 13 | 0 | 15 | 0.0% | 0.000 |
| 10th_DSCF0390 | 10th | 0 | 20 | 0 | 6 | 0.0% | 0.000 |
| bicentennial_DSCF0009 | bicentennial | 0 | 6 | 0 | 8 | 0.0% | 0.000 |
| bicentennial_DSCF0015 | bicentennial | 0 | 16 | 0 | 5 | 0.0% | 0.000 |
| bicentennial_DSCF0017 | bicentennial | 0 | 3 | 0 | 21 | 0.0% | 0.000 |
| bicentennial_DSCF0022 | bicentennial | 0 | 8 | 0 | 18 | 0.0% | 0.000 |
| bicentennial_DSCF0053 | bicentennial | 0 | 13 | 0 | 5 | 0.0% | 0.000 |
| bicentennial_DSCF0064 | bicentennial | 0 | 17 | 0 | 11 | 0.0% | 0.000 |
| bicentennial_DSCF0066 | bicentennial | 0 | 13 | 0 | 14 | 0.0% | 0.000 |
| bicentennial_DSCF0069 | bicentennial | 0 | 14 | 0 | 12 | 0.0% | 0.000 |
| bicentennial_DSCF0350 | bicentennial | 0 | 14 | 0 | 5 | 0.0% | 0.000 |
| bicentennial_DSCF0383 | bicentennial | 0 | 5 | 0 | 17 | 0.0% | 0.000 |
| bicentennial_DSCF0384 | bicentennial | 0 | 12 | 0 | 21 | 0.0% | 0.000 |
| bicentennial_DSCF0385 | bicentennial | 0 | 3 | 0 | 20 | 0.0% | 0.000 |

## Scoring parameters

- Pipeline: **blob**
- Dwell frames: 90
- Tolerance: ±2.0 s

## Scoring rules

- **ALARM**: TP if any alarm interval overlaps [event_start_s − 2.0, event_end_s + 2.0]
- **CLEAR**: FP if any alarm interval overlaps [event_start_s, event_end_s]
- Segments scored independently (overlapping windows double-count).