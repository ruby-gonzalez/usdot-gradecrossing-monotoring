# E12: LoRA fine-tuning (Qwen3-VL-8B_grid, frames variant B)

Clips: 290 with a 5-fold prediction. Every prediction comes from a model that never saw the clip's recording (or, for the site split, the clip's site).

| System | n | Merged F1 | Recall | Precision | FA rate | On-track F1 | On-track recall | 3-class acc. | Macro-F1 | Answers safe / too_close / on_track |
|---|---|---|---|---|---|---|---|---|---|---|
| LoRA, 5-fold by recording | 290 | 0.19 | 0.11 | 0.75 | 0.05 | 0.16 | 0.10 | 0.43 | 0.25 | 266 / 0 / 24 |
| zero-shot, same grid (5-fold folders) | 290 | 0.74 | 1.00 | 0.58 | 1.00 | 0.00 | 0.00 | 0.23 | 0.13 | 0 / 290 / 0 |
| LoRA, train one site / test other | 290 | 0.48 | 0.43 | 0.53 | 0.53 | 0.40 | 0.47 | 0.36 | 0.27 | 153 / 0 / 137 |
| E9 zero-shot, 6 separate frames (condition B) | 290 | 0.75 | 0.99 | 0.60 | 0.93 | 0.00 | 0.00 | 0.26 | 0.17 | 9 / 281 / 0 |

Paired test, LoRA vs zero-shot on the same grids (exact McNemar):

- merged decision: only LoRA right 115, only zero-shot right 151, p = 0.0317
- 3-class label: only LoRA right 125, only zero-shot right 67, p = 0.0000

Confusion, LoRA 5-fold (rows = truth):

| truth \ VLM | safe | too_close | on_track |
|---|---|---|---|
| safe | 115 | 0 | 6 |
| too_close | 59 | 0 | 8 |
| on_track | 92 | 0 | 10 |

By site and condition, LoRA 5-fold (merged F1 / FA rate / on-track recall):

| Subset | n | LoRA |
|---|---|---|
| site 10th | 137 | 0.08 / 0.00 / 0.02 |
| site bicentennial | 153 | 0.26 / 0.11 / 0.17 |
| day | 182 | 0.20 / 0.07 / 0.12 |
| dusk | 41 | 0.14 / 0.00 / 0.06 |
| night | 67 | 0.17 / 0.03 / 0.05 |
| storm / camera shake | 11 | 0.00 / 0.00 / 0.00 |

Same 249 clips, YOLO geometry (E6) vs LoRA:

| Method | Merged F1 | Recall | Precision | FA rate | On-track F1 | 3-class acc. |
|---|---|---|---|---|---|---|
| YOLO geometry v2 | 0.94 | 0.91 | 0.96 | 0.05 | 0.80 | 0.82 |
| LoRA VLM (5-fold) | 0.19 | 0.11 | 0.71 | 0.05 | 0.17 | 0.45 |

Training (final reported loss, peak memory):

- B_cv5/fold0: loss 0.40726070 → 0.10898949, peak 14.801 GB
- B_cv5/fold1: loss 0.32078660 → 0.10902100, peak 14.801 GB
- B_cv5/fold2: loss 0.52854376 → 0.14221595, peak 14.801 GB
- B_cv5/fold3: loss 0.35844378 → 0.12828088, peak 14.801 GB
- B_cv5/fold4: loss 0.37111864 → 0.13652167, peak 14.801 GB
- B_site/test_10th: loss 0.36996315 → 0.15748949, peak 14.801 GB
- B_site/test_bicentennial: loss 0.29080658 → 0.09447893, peak 14.801 GB
