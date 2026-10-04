# E9 — Zero-shot VLM: raw frames (A) vs danger zone highlighted (B)

Model: `Qwen3-VL-8B-Instruct-4bit` (local, MLX, greedy decoding). Segments with both conditions: **290** (on_track 102, too_close 67, safe 121).

## Main result

| Policy | Condition | F1 | Recall | Precision | False-alarm rate | AUC (confidence) |
|---|---|---|---|---|---|---|
| Merged (on track OR too close) | A — raw frames | 0.74 | 0.92 | 0.62 | 0.78 | 0.58 |
| Merged (on track OR too close) | B — zone highlighted | 0.75 | 0.99 | 0.60 | 0.93 | 0.53 |
| On-track only | A — raw frames | 0.02 | 0.01 | 1.00 | 0.00 | 0.50 |
| On-track only | B — zone highlighted | 0.00 | 0.00 | 0.00 | 0.00 | 0.50 |
| Merged | trivial baseline: always ALARM | 0.74 | 1.00 | 0.58 | 1.00 | 0.50 |

Answer distribution: A: {'too_close': 249, 'safe': 40, 'on_track': 1}; B: {'too_close': 281, 'safe': 9}

The model's own sub-answers (fraction of clips where the field is true, and how well it predicts truth):

| Condition | `stopped_vehicle` true | its merged F1 | `vehicle_over_rails` true | its on-track recall |
|---|---|---|---|---|
| A | 84% | 0.74 | 0% | 0.01 |
| B | 95% | 0.76 | 0% | 0.00 |

3-class (safe / too close / on track):

| Condition | Accuracy | Macro-F1 | Unparseable answers | Mean seconds / clip |
|---|---|---|---|---|
| A | 0.30 | 0.24 | 0 | 5.9 |
| B | 0.26 | 0.17 | 0 | 6.0 |

Confusion matrices (rows = truth, columns = VLM answer):

**A**

| truth \ VLM | safe | too_close | on_track |
|---|---|---|---|
| safe | 27 | 94 | 0 |
| too_close | 9 | 58 | 0 |
| on_track | 4 | 97 | 1 |

**B**

| truth \ VLM | safe | too_close | on_track |
|---|---|---|---|
| safe | 8 | 113 | 0 |
| too_close | 1 | 66 | 0 |
| on_track | 0 | 102 | 0 |

## Does the highlighted zone help? (paired test on the same clips)

| Measure | A right, B wrong | A wrong, B right | McNemar exact p |
|---|---|---|---|
| merged alarm decision | 19 | 12 | 0.281 |
| on-track decision | 1 | 0 | 1.000 |
| 3-class label | 20 | 8 | 0.036 |

A and B give the same label on 89% of clips.

## Answer consistency

Label contradicts the model's own fields (e.g. `too_close`/`on_track` with `stopped_vehicle: false`, or `on_track` with `vehicle_over_rails: false`):

- A: 5/290 (2%)
- B: 6/290 (2%)

## By site and condition (merged policy F1 / recall / FA rate)

| Subset | n | A | B |
|---|---|---|---|
| site 10th | 137 | 0.73 / 0.99 / 0.80 | 0.71 / 1.00 / 0.92 |
| site bicentennial | 153 | 0.75 / 0.88 / 0.75 | 0.78 / 0.99 / 0.95 |
| day | 182 | 0.73 / 0.92 / 0.97 | 0.76 / 0.99 / 1.00 |
| dusk | 41 | 0.78 / 1.00 / 1.00 | 0.78 / 1.00 / 1.00 |
| night | 67 | 0.78 / 0.87 / 0.31 | 0.69 / 1.00 / 0.78 |
| storm / camera shake | 11 | 0.78 / 1.00 / 1.00 | 0.78 / 1.00 / 1.00 |

## Reference on the same clips: YOLO footprint geometry (E6, merged policy, close <= 0.75)

| Method | n | F1 | Recall | Precision | FA rate |
|---|---|---|---|---|---|
| YOLO geometry v2 | 249 | 0.94 | 0.91 | 0.96 | 0.05 |
| VLM A — raw frames | 249 | 0.73 | 0.92 | 0.60 | 0.77 |
| VLM B — zone highlighted | 249 | 0.73 | 0.99 | 0.57 | 0.94 |

