# E30: the labelled-normal scores as a gate on YOLO + geometry, and as a finder of new events

YOLO + geometry (E8 rule) alone, v3 labels: recall 0.91 (225/247), 2.1 false alarms/h, precision 0.96.

## A. Gate: keep a YOLO alarm only if the score agrees

Threshold set on one crossing (keeps 95% of the alarm-worthy segments YOLO catches there), applied to the other; both test crossings added up.

| Gate | Recall | False alarms / h | Precision | Alarms removed |
|---|---|---|---|---|
| none (YOLO + geometry) | 0.91 (225/247) | 2.1 | 0.96 | 0 |
| old normal (V-JEPA) | 0.79 (196/247) | 0.8 | 0.98 | 35 of 209 |
| clear normal (V-JEPA) | 0.79 (196/247) | 0.3 | 0.99 | 36 of 209 |
| clear + traffic bank (V-JEPA) | 0.86 (213/247) | 1.1 | 0.98 | 18 of 209 |
| classifier (V-JEPA) | 0.85 (210/247) | 0.0 | 1.00 | 23 of 209 |
| old normal (ResNet-18) | 0.79 (194/247) | 0.0 | 1.00 | 41 of 209 |
| clear normal (ResNet-18) | 0.84 (207/247) | 0.0 | 1.00 | 28 of 209 |
| clear + traffic bank (ResNet-18) | 0.88 (217/247) | 0.5 | 0.99 | 15 of 209 |
| classifier (ResNet-18) | 0.86 (213/247) | 0.0 | 1.00 | 21 of 209 |

For comparison on the old v2 labels (E8): the old V-JEPA gate gave recall 0.84 at 1.3 false alarms/h (YOLO alone 0.93 at 5.3).

## B. Can V-JEPA find new events to label?

Stretches where the V-JEPA classifier (trained without that recording) holds danger >= 0.5 for 3 s: **251**.
- 213 overlap labelled segments: 169 of them (79%) overlap a too-close / on-the-tracks segment; the rest only safe segments. This is the expected precision of the new ones, if they are like the labelled ones.
- **38 overlap no labelled segment** (5 min in total): new candidates. Area occupied (Track 2 truth) in 89% of them; YOLO + geometry also alarmed in 53%.
- By site: 10th 16, bicentennial 22.

Review page: `data/railwayvids_work/review_vjepa_e30/index.html` (38 items).

