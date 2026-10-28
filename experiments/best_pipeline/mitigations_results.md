# E42c: mitigations on the best pipeline's detections (YOLO11m, hand-drawn zones, v4 labels)

| Variant | Merged recall | False/h | Precision | On-track recall | On-track false/h | Merged, late +3 s | False/h |
|---|---|---|---|---|---|---|---|
| baseline (E41) | 0.92 (251/274) | 3.7 | 0.93 | 0.68 (79/117) | 2.7 | 0.94 (257/274) | 3.7 |
| G appearance <= 0.3 | 0.88 (242/274) | 2.1 | 0.96 | 0.65 (76/117) | 1.3 | 0.91 (250/274) | 2.1 |
| G appearance <= 0.4 | 0.89 (244/274) | 2.4 | 0.96 | 0.64 (75/117) | 1.6 | 0.92 (252/274) | 2.4 |
| G appearance <= 0.5 | 0.89 (244/274) | 3.4 | 0.93 | 0.64 (75/117) | 1.9 | 0.92 (253/274) | 3.4 |
| G appearance <= 0.6 | 0.91 (250/274) | 3.4 | 0.94 | 0.68 (79/117) | 2.1 | 0.94 (258/274) | 3.4 |
| C dwell on rails | 0.92 (252/274) | 4.0 | 0.92 | 0.71 (83/117) | 3.7 | 0.94 (258/274) | 4.0 |
| D far 5% | 0.93 (255/274) | 4.5 | 0.92 | 0.68 (79/117) | 2.7 | 0.95 (260/274) | 4.5 |
| H cut-off by distance | 0.87 (238/274) | 1.6 | 0.97 | 0.68 (79/117) | 2.7 | 0.89 (243/274) | 1.6 |
| G0.5 + C + D | 0.91 (248/274) | 5.0 | 0.91 | 0.68 (79/117) | 2.9 | 0.93 (256/274) | 5.0 |
| G0.5 + C + D + H | 0.85 (233/274) | 1.9 | 0.96 | 0.68 (79/117) | 2.9 | 0.88 (240/274) | 1.9 |
| C + D | 0.93 (256/274) | 4.8 | 0.91 | 0.71 (83/117) | 3.7 | 0.95 (261/274) | 4.8 |
| C + D + H | 0.88 (241/274) | 2.1 | 0.96 | 0.71 (83/117) | 3.7 | 0.90 (246/274) | 2.1 |

HIGH / NORMAL split (V-JEPA kNN confidence from the E41 runs):

| Variant | All alarms: recall · false/h | HIGH only: recall · false/h |
|---|---|---|
| baseline (E41) | 0.92 (251) · 3.7 | 0.82 (225) · 1.3 |
| C + D | 0.93 (256) · 4.8 | 0.83 (228) · 2.1 |
| G0.6 + C + D | 0.93 (254) · 4.5 | 0.83 (228) · 2.1 |

## What it shows

- **C + D (dwell on the rails + 5% for far-side too-close areas) is the best mitigation under 'catch every real event':**
  +5 events (251 -> 256), on-track 0.68 -> 0.71, for +1.1 false alarms/h (HIGH-level +0.8/h).
- **G, the appearance check**, removes the stream-of-cars stops only at settings that also split real stops (a car's
  colour histogram changes with headlights, shadows and occlusion): 0.3-0.5 lose 7-9 events; 0.6 is about neutral.
  A tracker with a learned re-identification model is the next thing to try for this flaw.
- **H, judging cut-off boxes by distance**, halves the false alarms (3.7 -> 1.6/h) but loses 13 events: the bicentennial
  corner needs the zone redrawn to end at the near stop line, not a rule.
- With the 3-s grace in scoring (an alarm up to 3 s after a short clip), C + D reaches 0.95 (261/274).
