# Tier 2 #12: a live-capable normal view for V-JEPA 2 and ResNet-18 (v4 labels)

Empty = no YOLO box touching the rail zone or too-close areas within +-1 s. Share of seconds that are empty: 10th_day 16%, 10th_night 34%, bic_day 10%, bic_night 23%.

YOLO-empty seconds that the truth calls clear: 97% (of labelled seconds; the rest are traffic / too close / on the tracks).

## V-JEPA 2

Rolling view (B) fell back to A on 50% of seconds (start of a recording).

| Normal view | Needs | AUC danger vs normal traffic | AUC danger vs clear | AUC traffic vs clear | Gate: recall · false/h (cross-site) |
|---|---|---|---|---|---|
| E29 old (40 moments, same video) | future frames | 0.66 | 0.91 | 0.90 | 0.79 · 0.8 |
| E29 clear (truth-clear, other recordings) | labels | 0.76 | 0.96 | 0.89 | 0.76 · 0.3 |
| A auto: YOLO-empty, other recordings | earlier footage of the camera | 0.75 | 0.96 | 0.90 | 0.76 · 0.0 |
| B rolling: YOLO-empty, same recording, past 5 min | nothing (live) | 0.74 | 0.96 | 0.91 | 0.77 · 0.3 |

## ResNet-18

Rolling view (B) fell back to A on 50% of seconds (start of a recording).

| Normal view | Needs | AUC danger vs normal traffic | AUC danger vs clear | AUC traffic vs clear | Gate: recall · false/h (cross-site) |
|---|---|---|---|---|---|
| E29 old (40 moments, same video) | future frames | 0.84 | 0.97 | 0.85 | 0.76 · 0.0 |
| E29 clear (truth-clear, other recordings) | labels | 0.89 | 0.96 | 0.73 | 0.77 · 0.0 |
| A auto: YOLO-empty, other recordings | earlier footage of the camera | 0.89 | 0.96 | 0.74 | 0.77 · 0.0 |
| B rolling: YOLO-empty, same recording, past 5 min | nothing (live) | 0.89 | 0.97 | 0.81 | 0.78 · 0.0 |

Gate = keep a YOLO + geometry alarm only if the score held 3 s reaches the threshold during it; threshold keeps 95% of the alarm-worthy segments YOLO catches on one crossing, tested on the other. YOLO alone on v4: 0.90 · 2.1/h.
