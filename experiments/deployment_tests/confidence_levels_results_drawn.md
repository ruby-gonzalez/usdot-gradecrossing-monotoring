# Tier 2 #7: model agreement as confidence levels (Track 1, merged policy, v4 labels)

274 alarm-worthy clips; 3.77 h. Precision = alarms on alarm-worthy clips / alarms on any labelled clip.

| Second model for HIGH | Level | Alarms / h | Precision | At unlabelled moments | Real events caught (cumulative recall) |
|---|---|---|---|---|---|
| V-JEPA classifier | HIGH (YOLO + agreement) | 50.4 | 0.97 (181/187) | 2% | +236 → 0.86 (236/274) |
| V-JEPA classifier | NORMAL (YOLO only) | 5.3 | 0.70 (14/20) | 0% | +12 → 0.91 (248/274) |
| V-JEPA classifier | CHECK (V-JEPA only, no YOLO) | 11.7 | 0.16 (7/44) | 0% | +8 → 0.93 (256/274) |
| ResNet-18 bank | HIGH (YOLO + agreement) | 49.9 | 0.97 (179/185) | 2% | +231 → 0.84 (231/274) |
| ResNet-18 bank | NORMAL (YOLO only) | 5.8 | 0.73 (16/22) | 0% | +17 → 0.91 (248/274) |
| ResNet-18 bank | CHECK (V-JEPA only, no YOLO) | 11.7 | 0.16 (7/44) | 0% | +8 → 0.93 (256/274) |
| either (V-JEPA or ResNet) | HIGH (YOLO + agreement) | 52.0 | 0.96 (186/193) | 2% | +241 → 0.88 (241/274) |
| either (V-JEPA or ResNet) | NORMAL (YOLO only) | 3.7 | 0.64 (9/14) | 0% | +7 → 0.91 (248/274) |
| either (V-JEPA or ResNet) | CHECK (V-JEPA only, no YOLO) | 11.7 | 0.16 (7/44) | 0% | +8 → 0.93 (256/274) |
| both (V-JEPA and ResNet) | HIGH (YOLO + agreement) | 48.3 | 0.97 (174/179) | 2% | +226 → 0.82 (226/274) |
| both (V-JEPA and ResNet) | NORMAL (YOLO only) | 7.4 | 0.75 (21/28) | 0% | +22 → 0.91 (248/274) |
| both (V-JEPA and ResNet) | CHECK (V-JEPA only, no YOLO) | 11.7 | 0.16 (7/44) | 0% | +8 → 0.93 (256/274) |
