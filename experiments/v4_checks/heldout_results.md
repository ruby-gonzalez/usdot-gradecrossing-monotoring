# Tier 1 #1: Track 1 settings chosen without the data they are scored on (v4 labels)

28 settings; recall-first choice (highest recall, then fewest false alarms within 0.01 recall).

## Merged policy (on the tracks OR too close)

Fixed E8 (box 1/4, old zone, distance 0.75): recall 0.90 (246/274), 2.1 false alarms/h, precision 0.96.

| Choice rule | Chosen how | Setting(s) chosen | Recall | False alarms / h | Precision |
|---|---|---|---|---|---|
| max recall | in-sample (all 23) | mask 1/2 / new / dist 1.0 | 0.95 (261/274) | 10.3 | 0.83 |
| max recall | **leave one recording out** | mask 1/2 / new / dist 1.0 (21x), mask 1/4 / new / dist 1.0 (1x) | **0.95** (259/274) | **11.4** | 0.81 |
| max recall | **cross-site** | 10th: mask 1/2 / new / dist 1.0; bic: mask 1/4 / old / dist 1.0 | **0.91** (248/274) | **4.8** | 0.92 |
| max recall, <= 3 false/h | in-sample (all 23) | cut-off-box rule / old / dist 0.75 | 0.91 (249/274) | 2.1 | 0.96 |
| max recall, <= 3 false/h | **leave one recording out** | cut-off-box rule / old / dist 0.75 (21x), box 1/4 / old / dist 0.75 (2x) | **0.90** (246/274) | **2.1** | 0.96 |
| max recall, <= 3 false/h | **cross-site** | 10th: cut-off-box rule / old / dist 0.75; bic: box 1/4 / old / dist 0.75 | **0.90** (246/274) | **2.1** | 0.96 |
| best F1 | in-sample (all 23) | cut-off-box rule / old / dist 0.75 | 0.91 (249/274) | 2.1 | 0.96 |
| best F1 | **leave one recording out** | cut-off-box rule / old / dist 0.75 (23x) | **0.91** (249/274) | **2.1** | 0.96 |
| best F1 | **cross-site** | 10th: cut-off-box rule / old / dist 0.75; bic: mask 1/2 / old / dist 0.75 | **0.89** (243/274) | **1.9** | 0.97 |

All settings scored on all 23 recordings (for reference):

| Setting | Recall | False alarms / h |
|---|---|---|
| box 1/4 / old / dist 0.5 | 0.76 | 1.9 |
| box 1/4 / old / dist 0.75 | 0.90 | 2.1 |
| box 1/4 / old / dist 1.0 | 0.93 | 7.2 |
| box 1/4 / new / dist 0.5 | 0.71 | 1.9 |
| box 1/4 / new / dist 0.75 | 0.88 | 4.8 |
| box 1/4 / new / dist 1.0 | 0.95 | 11.4 |
| box 1/4 / new / areas | 0.93 | 5.0 |
| cut-off-box rule / old / dist 0.5 | 0.77 | 1.9 |
| cut-off-box rule / old / dist 0.75 | 0.91 | 2.1 |
| cut-off-box rule / old / dist 1.0 | 0.93 | 7.2 |
| cut-off-box rule / new / dist 0.5 | 0.72 | 1.9 |
| cut-off-box rule / new / dist 0.75 | 0.89 | 4.8 |
| cut-off-box rule / new / dist 1.0 | 0.95 | 11.4 |
| cut-off-box rule / new / areas | 0.93 | 5.0 |
| mask 1/4 / old / dist 0.5 | 0.74 | 1.6 |
| mask 1/4 / old / dist 0.75 | 0.88 | 1.9 |
| mask 1/4 / old / dist 1.0 | 0.91 | 4.5 |
| mask 1/4 / new / dist 0.5 | 0.70 | 1.9 |
| mask 1/4 / new / dist 0.75 | 0.87 | 2.4 |
| mask 1/4 / new / dist 1.0 | 0.93 | 10.1 |
| mask 1/4 / new / areas | 0.92 | 4.2 |
| mask 1/2 / old / dist 0.5 | 0.80 | 1.6 |
| mask 1/2 / old / dist 0.75 | 0.89 | 1.9 |
| mask 1/2 / old / dist 1.0 | 0.93 | 5.0 |
| mask 1/2 / new / dist 0.5 | 0.80 | 1.9 |
| mask 1/2 / new / dist 0.75 | 0.89 | 2.4 |
| mask 1/2 / new / dist 1.0 | 0.95 | 10.3 |
| mask 1/2 / new / areas | 0.90 | 3.4 |

## On-track policy

Fixed E8 (box 1/4, old zone, distance 0.75): recall 0.73 (85/117), 3.4 false alarms/h, precision 0.84.

| Choice rule | Chosen how | Setting(s) chosen | Recall | False alarms / h | Precision |
|---|---|---|---|---|---|
| max recall | in-sample (all 23) | mask 1/2 / new / dist 0.5 | 0.80 (94/117) | 3.7 | 0.85 |
| max recall | **leave one recording out** | mask 1/2 / new / dist 0.5 (21x), cut-off-box rule / new / dist 0.5 (2x) | **0.74** (86/117) | **3.7** | 0.85 |
| max recall | **cross-site** | 10th: cut-off-box rule / old / dist 0.5; bic: mask 1/2 / new / dist 0.5 | **0.75** (88/117) | **4.8** | 0.81 |
| max recall, <= 3 false/h | in-sample (all 23) | cut-off-box rule / new / dist 0.5 | 0.77 (90/117) | 2.9 | 0.88 |
| max recall, <= 3 false/h | **leave one recording out** | box 1/4 / new / dist 0.5 (12x), cut-off-box rule / new / dist 0.5 (11x) | **0.75** (88/117) | **2.9** | 0.87 |
| max recall, <= 3 false/h | **cross-site** | 10th: cut-off-box rule / old / dist 0.5; bic: mask 1/2 / new / dist 0.5 | **0.75** (88/117) | **4.8** | 0.81 |
| best F1 | in-sample (all 23) | mask 1/2 / new / dist 0.5 | 0.80 (94/117) | 3.7 | 0.85 |
| best F1 | **leave one recording out** | mask 1/2 / new / dist 0.5 (19x), cut-off-box rule / new / dist 0.5 (4x) | **0.73** (85/117) | **4.2** | 0.83 |
| best F1 | **cross-site** | 10th: cut-off-box rule / new / dist 0.5; bic: mask 1/2 / new / dist 0.5 | **0.76** (89/117) | **4.2** | 0.83 |

All settings scored on all 23 recordings (for reference):

| Setting | Recall | False alarms / h |
|---|---|---|
| box 1/4 / old / dist 0.5 | 0.73 | 3.4 |
| box 1/4 / old / dist 0.75 | 0.73 | 3.4 |
| box 1/4 / old / dist 1.0 | 0.73 | 3.4 |
| box 1/4 / new / dist 0.5 | 0.72 | 2.7 |
| box 1/4 / new / dist 0.75 | 0.72 | 2.7 |
| box 1/4 / new / dist 1.0 | 0.72 | 2.7 |
| box 1/4 / new / areas | 0.72 | 2.7 |
| cut-off-box rule / old / dist 0.5 | 0.77 | 3.7 |
| cut-off-box rule / old / dist 0.75 | 0.77 | 3.7 |
| cut-off-box rule / old / dist 1.0 | 0.77 | 3.7 |
| cut-off-box rule / new / dist 0.5 | 0.77 | 2.9 |
| cut-off-box rule / new / dist 0.75 | 0.77 | 2.9 |
| cut-off-box rule / new / dist 1.0 | 0.77 | 2.9 |
| cut-off-box rule / new / areas | 0.77 | 2.9 |
| mask 1/4 / old / dist 0.5 | 0.67 | 2.9 |
| mask 1/4 / old / dist 0.75 | 0.67 | 2.9 |
| mask 1/4 / old / dist 1.0 | 0.67 | 2.9 |
| mask 1/4 / new / dist 0.5 | 0.63 | 2.1 |
| mask 1/4 / new / dist 0.75 | 0.63 | 2.1 |
| mask 1/4 / new / dist 1.0 | 0.63 | 2.1 |
| mask 1/4 / new / areas | 0.63 | 2.1 |
| mask 1/2 / old / dist 0.5 | 0.78 | 4.5 |
| mask 1/2 / old / dist 0.75 | 0.78 | 4.5 |
| mask 1/2 / old / dist 1.0 | 0.78 | 4.5 |
| mask 1/2 / new / dist 0.5 | 0.80 | 3.7 |
| mask 1/2 / new / dist 0.75 | 0.80 | 3.7 |
| mask 1/2 / new / dist 1.0 | 0.80 | 3.7 |
| mask 1/2 / new / areas | 0.80 | 3.7 |

