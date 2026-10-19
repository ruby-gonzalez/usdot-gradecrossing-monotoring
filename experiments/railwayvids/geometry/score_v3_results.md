# Track 1 on v2 vs v3 (v2 + R. Gonzalez's labels)

Same alarms as E8 / E19 (continuous 3.8 h). Only the labels change.

| | v2 | v3 |
|---|---|---|
| segments `on` | 102 | 114 |
| segments `close` | 67 | 133 |
| segments `safe` | 121 | 269 |
| segments `not scored` | 65 | 3 |

## On-track policy

| Variant | Data | Recall | False/h | Precision | F1 |
|---|---|---|---|---|---|
| E8: box, old zone, distance | v2 | 0.75 (76/102) | 3.4 | 0.83 | 0.78 |
| E8: box, old zone, distance | v3 | 0.72 (82/114) | 3.4 | 0.84 | 0.77 |
| fix 1: cut-off-box rule, old zone | v2 | 0.79 (81/102) | 3.7 | 0.84 | 0.81 |
| fix 1: cut-off-box rule, old zone | v3 | 0.76 (87/114) | 3.7 | 0.84 | 0.80 |
| fix 2a+2b: box, new rail zone, too-close areas | v2 | 0.78 (80/102) | 2.4 | 0.88 | 0.83 |
| fix 2a+2b: box, new rail zone, too-close areas | v3 | 0.74 (84/114) | 2.7 | 0.88 | 0.80 |
| 1+2: cut-off-box rule, new rail zone, too-close areas | v2 | 0.84 (86/102) | 2.7 | 0.89 | 0.86 |
| 1+2: cut-off-box rule, new rail zone, too-close areas | v3 | 0.79 (90/114) | 2.9 | 0.88 | 0.83 |
| 1+2: mask 1/4, new rail zone, too-close areas | v2 | 0.69 (70/102) | 1.9 | 0.90 | 0.78 |
| 1+2: mask 1/4, new rail zone, too-close areas | v3 | 0.65 (74/114) | 2.1 | 0.89 | 0.75 |

## Merged policy (on the tracks OR too close)

| Variant | Data | Recall | False/h | Precision | F1 |
|---|---|---|---|---|---|
| E8: box, old zone, distance | v2 | 0.93 (158/169) | 5.3 | 0.88 | 0.91 |
| E8: box, old zone, distance | v3 | 0.91 (225/247) | 2.1 | 0.96 | 0.94 |
| fix 1: cut-off-box rule, old zone | v2 | 0.94 (159/169) | 5.3 | 0.88 | 0.91 |
| fix 1: cut-off-box rule, old zone | v3 | 0.92 (228/247) | 2.1 | 0.96 | 0.94 |
| fix 2a+2b: box, new rail zone, too-close areas | v2 | 0.95 (161/169) | 6.1 | 0.86 | 0.91 |
| fix 2a+2b: box, new rail zone, too-close areas | v3 | 0.92 (228/247) | 5.3 | 0.91 | 0.92 |
| 1+2: cut-off-box rule, new rail zone, too-close areas | v2 | 0.95 (161/169) | 6.1 | 0.86 | 0.91 |
| 1+2: cut-off-box rule, new rail zone, too-close areas | v3 | 0.92 (228/247) | 5.3 | 0.91 | 0.92 |
| 1+2: mask 1/4, new rail zone, too-close areas | v2 | 0.95 (161/169) | 5.3 | 0.88 | 0.91 |
| 1+2: mask 1/4, new rail zone, too-close areas | v3 | 0.91 (226/247) | 4.5 | 0.92 | 0.92 |
