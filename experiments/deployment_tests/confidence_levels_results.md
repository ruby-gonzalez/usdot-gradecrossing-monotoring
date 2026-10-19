# Tier 2 #7: model agreement as confidence levels (Track 1, merged policy, v4 labels)

274 alarm-worthy clips; 3.77 h. Precision = alarms on alarm-worthy clips / alarms on any labelled clip.

| Second model for HIGH | Level | Alarms / h | Precision | At unlabelled moments | Real events caught (cumulative recall) |
|---|---|---|---|---|---|
| V-JEPA classifier | HIGH (YOLO + agreement) | 48.8 | 1.00 (184/184) | 0% | +230 → 0.84 (230/274) |
| V-JEPA classifier | NORMAL (YOLO only) | 6.6 | 0.68 (17/25) | 0% | +16 → 0.90 (246/274) |
| V-JEPA classifier | CHECK (V-JEPA only, no YOLO) | 14.6 | 0.20 (11/55) | 0% | +14 → 0.95 (260/274) |
| ResNet-18 bank | HIGH (YOLO + agreement) | 50.4 | 0.99 (189/190) | 0% | +237 → 0.86 (237/274) |
| ResNet-18 bank | NORMAL (YOLO only) | 5.0 | 0.63 (12/19) | 0% | +9 → 0.90 (246/274) |
| ResNet-18 bank | CHECK (V-JEPA only, no YOLO) | 14.6 | 0.20 (11/55) | 0% | +14 → 0.95 (260/274) |
| either (V-JEPA or ResNet) | HIGH (YOLO + agreement) | 51.2 | 0.99 (192/193) | 0% | +238 → 0.87 (238/274) |
| either (V-JEPA or ResNet) | NORMAL (YOLO only) | 4.2 | 0.56 (9/16) | 0% | +8 → 0.90 (246/274) |
| either (V-JEPA or ResNet) | CHECK (V-JEPA only, no YOLO) | 14.6 | 0.20 (11/55) | 0% | +14 → 0.95 (260/274) |
| both (V-JEPA and ResNet) | HIGH (YOLO + agreement) | 48.0 | 1.00 (181/181) | 0% | +229 → 0.84 (229/274) |
| both (V-JEPA and ResNet) | NORMAL (YOLO only) | 7.4 | 0.71 (20/28) | 0% | +17 → 0.90 (246/274) |
| both (V-JEPA and ResNet) | CHECK (V-JEPA only, no YOLO) | 14.6 | 0.20 (11/55) | 0% | +14 → 0.95 (260/274) |
