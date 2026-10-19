# E7 on v4: learned clip classifier, geometry with and without V-JEPA / ResNet scores (leave-one-recording-out)

554 scorable clips (117 on the tracks, 157 too close, 280 safe), 23 recordings.

| Task | Method | F1 | Recall | Precision | Safe clips alarmed | AUC |
|---|---|---|---|---|---|---|
| merged (alarm-worthy vs safe) | E8 rule (alarm overlaps the clip) | 0.93 | 0.90 | 0.97 | 0.03 | — |
| merged (alarm-worthy vs safe) | gradient boosting, geometry | 0.93 | 0.93 | 0.93 | 0.06 | 0.96 |
| merged (alarm-worthy vs safe) | gradient boosting, geometry + V-JEPA / ResNet scores | 0.93 | 0.92 | 0.94 | 0.06 | 0.98 |
| on the tracks vs rest | E8 rule (alarm overlaps the clip) | 0.77 | 0.73 | 0.83 | 0.04 | — |
| on the tracks vs rest | gradient boosting, geometry | 0.82 | 0.84 | 0.80 | 0.06 | 0.95 |
| on the tracks vs rest | gradient boosting, geometry + V-JEPA / ResNet scores | 0.81 | 0.79 | 0.83 | 0.04 | 0.96 |
