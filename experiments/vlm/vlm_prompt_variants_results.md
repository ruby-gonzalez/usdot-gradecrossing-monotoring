# E10: VLM prompt variants (Qwen3-VL-8B, zero-shot, local)

Clips with every condition: **290** (on_track 102, too_close 67, safe 121). Same 6 frames per clip for all conditions; greedy decoding.

## Main comparison

| Condition | Merged F1 | Recall | Precision | FA rate | On-track F1 | On-track recall | 3-class acc. | Macro-F1 | Answers (safe / too_close / on_track) | s / clip |
|---|---|---|---|---|---|---|---|---|---|---|
| A: original prompt | 0.74 | 0.92 | 0.62 | 0.78 | 0.02 | 0.01 | 0.30 | 0.24 | 40 / 249 / 1 | 5.9 |
| B: original + zone highlighted | 0.75 | 0.99 | 0.60 | 0.93 | 0.00 | 0.00 | 0.26 | 0.17 | 9 / 281 / 0 | 6.0 |
| T: tight wording | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.42 | 0.20 | 290 / 0 / 0 | 5.7 |
| V: per-vehicle box | 0.75 | 1.00 | 0.60 | 0.95 | 0.00 | 0.00 | 0.25 | 0.16 | 6 / 284 / 0 | 5.7 |
| TV: tight + per-vehicle box | 0.01 | 0.01 | 1.00 | 0.00 | 0.00 | 0.00 | 0.42 | 0.20 | 289 / 1 / 0 | 5.7 |
| trivial: always ALARM | 0.74 | 1.00 | 0.58 | 1.00 | — | — | — | — | — | — |

## Paired comparison with A (same clips, exact McNemar test)

| Condition | Merged decision: only A right / only it right (p) | 3-class label: only A right / only it right (p) |
|---|---|---|
| B: original + zone highlighted | 19 / 12 (p = 0.281) | 20 / 8 (p = 0.036) |
| T: tight wording | 156 / 94 (p = 0.000) | 59 / 94 (p = 0.006) |
| V: per-vehicle box | 22 / 14 (p = 0.243) | 23 / 10 (p = 0.035) |
| TV: tight + per-vehicle box | 155 / 94 (p = 0.000) | 59 / 94 (p = 0.006) |

**Confusion: A: original prompt** (rows = truth)

| truth \ VLM | safe | too_close | on_track |
|---|---|---|---|
| safe | 27 | 94 | 0 |
| too_close | 9 | 58 | 0 |
| on_track | 4 | 97 | 1 |

**Confusion: B: original + zone highlighted** (rows = truth)

| truth \ VLM | safe | too_close | on_track |
|---|---|---|---|
| safe | 8 | 113 | 0 |
| too_close | 1 | 66 | 0 |
| on_track | 0 | 102 | 0 |

**Confusion: T: tight wording** (rows = truth)

| truth \ VLM | safe | too_close | on_track |
|---|---|---|---|
| safe | 121 | 0 | 0 |
| too_close | 67 | 0 | 0 |
| on_track | 102 | 0 | 0 |

**Confusion: V: per-vehicle box** (rows = truth)

| truth \ VLM | safe | too_close | on_track |
|---|---|---|---|
| safe | 6 | 115 | 0 |
| too_close | 0 | 67 | 0 |
| on_track | 0 | 102 | 0 |

**Confusion: TV: tight + per-vehicle box** (rows = truth)

| truth \ VLM | safe | too_close | on_track |
|---|---|---|---|
| safe | 121 | 0 | 0 |
| too_close | 67 | 0 | 0 |
| on_track | 101 | 1 | 0 |

### V: per-vehicle box: what the model says about the boxed vehicle

- Clips with a boxed vehicle: 290/290 (no YOLO vehicle: whole-scene fallback).
- Boxed vehicle stood still >= 2 s (YOLO): 87%. The model says `stopped_vehicle` true on 96%. Agreement with YOLO stationarity: 85%.
- Boxed vehicle's footprint on the rail band (geometry): 36%. The model says `vehicle_over_rails` true on 0%. Agreement: 64%.

- Merged F1 on boxed clips only: 0.75 (recall 1.00, FA 0.95).

### TV: tight + per-vehicle box: what the model says about the boxed vehicle

- Clips with a boxed vehicle: 290/290 (no YOLO vehicle: whole-scene fallback).
- Boxed vehicle stood still >= 2 s (YOLO): 87%. The model says `stopped_vehicle` true on 32%. Agreement with YOLO stationarity: 45%.
- Boxed vehicle's footprint on the rail band (geometry): 36%. The model says `vehicle_over_rails` true on 0%. Agreement: 64%.

- Merged F1 on boxed clips only: 0.01 (recall 0.01, FA 0.00).

## By site and condition (merged F1 / FA rate)

| Subset | n | A | B | T | V | TV |
|---|---|---|---|---|---|---|
| site 10th | 137 | 0.73 / 0.80 | 0.71 / 0.92 | 0.00 / 0.00 | 0.70 / 1.00 | 0.03 / 0.00 |
| site bicentennial | 153 | 0.75 / 0.75 | 0.78 / 0.95 | 0.00 / 0.00 | 0.79 / 0.89 | 0.00 / 0.00 |
| day | 182 | 0.73 / 0.97 | 0.76 / 1.00 | 0.00 / 0.00 | 0.76 / 1.00 | 0.00 / 0.00 |
| dusk | 41 | 0.78 / 1.00 | 0.78 / 1.00 | 0.00 / 0.00 | 0.78 / 1.00 | 0.07 / 0.00 |
| night | 67 | 0.78 / 0.31 | 0.69 / 0.78 | 0.00 / 0.00 | 0.67 / 0.83 | 0.00 / 0.00 |
| storm / camera shake | 11 | 0.78 / 1.00 | 0.78 / 1.00 | 0.00 / 0.00 | 0.78 / 1.00 | 0.25 / 0.00 |

## Reference on the same 249 clips: YOLO footprint geometry (E6)

| Method | Merged F1 | Recall | Precision | FA rate |
|---|---|---|---|---|
| YOLO geometry v2 | 0.94 | 0.91 | 0.96 | 0.05 |
| VLM A: original prompt | 0.73 | 0.92 | 0.60 | 0.77 |
| VLM B: original + zone highlighted | 0.73 | 0.99 | 0.57 | 0.94 |
| VLM T: tight wording | 0.00 | 0.00 | 0.00 | 0.00 |
| VLM V: per-vehicle box | 0.73 | 1.00 | 0.57 | 0.95 |
| VLM TV: tight + per-vehicle box | 0.01 | 0.01 | 1.00 | 0.00 |

