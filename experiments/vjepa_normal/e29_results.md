# E29: V-JEPA with a labelled normal (and ResNet-18 the same way)

23 recordings. Labelled seconds: clear 3462, traffic 1307, close 2227, on 1681. Area = rail zone + too-close areas (zones drawn by hand).

## V-JEPA 2

### 1. Distance to normal, per class (max over area patches; median [25th–75th percentile])

| Normal view | clear | normal traffic | too close | on the tracks | AUC danger vs traffic | AUC danger vs clear | AUC traffic vs clear |
|---|---|---|---|---|---|---|---|
| old: 40 moments of the same video | 0.167 [0.133–0.226] | 0.319 [0.267–0.377] | 0.371 [0.276–0.443] | 0.406 [0.354–0.454] | 0.67 | 0.92 | 0.90 |
| clear seconds, other recordings | 0.224 [0.174–0.290] | 0.395 [0.337–0.453] | 0.477 [0.414–0.541] | 0.505 [0.452–0.547] | 0.77 | 0.96 | 0.89 |
| nearest of clear + traffic seconds, other recordings | 0.122 [0.104–0.149] | 0.149 [0.135–0.171] | 0.295 [0.180–0.388] | 0.292 [0.224–0.385] | 0.87 | 0.91 | 0.73 |

### 2. As a Track 1 detector (held for 3 windows; threshold set on one crossing, tested on the other)

| Normal view | Tested on | Threshold | Recall (alarm-worthy segments) | False alarms / h |
|---|---|---|---|---|
| old | bicentennial | 0.226 | 0.97 (134/138) | 47.3 |
| old | 10th | 0.287 | 0.71 (77/109) | 33.3 |
| clear | bicentennial | 0.352 | 0.96 (133/138) | 28.0 |
| clear | 10th | 0.409 | 0.69 (75/109) | 12.2 |
| bank | bicentennial | 0.137 | 0.96 (132/138) | 15.3 |
| bank | 10th | 0.150 | 0.84 (92/109) | 16.6 |

### 3b. Classifier on the features (leave-one-recording-out)

- Danger vs safe, per second: AUC **0.96**; danger vs normal traffic 0.92; danger vs clear 0.97.
- Four classes (clear / traffic / too close / on the tracks): macro-F1 0.69, accuracy 0.73.

| true \ predicted | clear | traffic | close | on |
|---|---|---|---|---|
| clear | 3149 | 196 | 110 | 7 |
| traffic | 122 | 862 | 264 | 59 |
| close | 91 | 274 | 1307 | 555 |
| on | 19 | 90 | 552 | 1020 |

| Classifier probability held 3 s, threshold 0.5 | Recall | False alarms / h |
|---|---|---|
| 10th | 0.85 (93/109) | 12.8 |
| bicentennial | 0.90 (124/138) | 9.2 |
| all | 0.88 (217/247) | 10.9 |

## ResNet-18

### 1. Distance to normal, per class (max over area patches; median [25th–75th percentile])

| Normal view | clear | normal traffic | too close | on the tracks | AUC danger vs traffic | AUC danger vs clear | AUC traffic vs clear |
|---|---|---|---|---|---|---|---|
| old: 40 moments of the same video | 0.045 [0.028–0.079] | 0.108 [0.079–0.154] | 0.258 [0.139–0.346] | 0.319 [0.234–0.360] | 0.85 | 0.97 | 0.85 |
| clear seconds, other recordings | 0.090 [0.062–0.133] | 0.146 [0.109–0.202] | 0.336 [0.227–0.396] | 0.373 [0.298–0.416] | 0.89 | 0.96 | 0.73 |
| nearest of clear + traffic seconds, other recordings | 0.044 [0.026–0.064] | 0.043 [0.030–0.082] | 0.155 [0.085–0.208] | 0.152 [0.107–0.197] | 0.86 | 0.89 | 0.55 |

### 2. As a Track 1 detector (held for 3 windows; threshold set on one crossing, tested on the other)

| Normal view | Tested on | Threshold | Recall (alarm-worthy segments) | False alarms / h |
|---|---|---|---|---|
| old | bicentennial | 0.092 | 0.99 (136/138) | 29.0 |
| old | 10th | 0.152 | 0.71 (77/109) | 6.7 |
| clear | bicentennial | 0.158 | 0.98 (135/138) | 6.1 |
| clear | 10th | 0.236 | 0.75 (82/109) | 8.3 |
| bank | bicentennial | 0.053 | 0.97 (134/138) | 8.1 |
| bank | 10th | 0.065 | 0.88 (96/109) | 8.3 |

### 3b. Classifier on the features (leave-one-recording-out)

- Danger vs safe, per second: AUC **0.94**; danger vs normal traffic 0.89; danger vs clear 0.96.
- Four classes (clear / traffic / too close / on the tracks): macro-F1 0.64, accuracy 0.68.

| true \ predicted | clear | traffic | close | on |
|---|---|---|---|---|
| clear | 3022 | 184 | 249 | 7 |
| traffic | 140 | 779 | 331 | 57 |
| close | 107 | 367 | 1102 | 651 |
| on | 23 | 104 | 555 | 999 |

| Classifier probability held 3 s, threshold 0.5 | Recall | False alarms / h |
|---|---|---|
| 10th | 0.91 (99/109) | 13.9 |
| bicentennial | 0.92 (127/138) | 14.2 |
| all | 0.91 (226/247) | 14.1 |

Reference on the same labels: YOLO + geometry (E8 rule, v3 labels) recall 0.91 at 2.1 false alarms/h.

