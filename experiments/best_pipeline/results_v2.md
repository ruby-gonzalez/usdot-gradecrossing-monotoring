# E43: the best pipeline v2 (E41 + E42 dwell rule + 5 % beyond the tracks), all recordings

23 recordings, 3.77 h, v4 labels and Track 2 truth. YOLO11m 960 px 5 fps; hand-drawn zones (E39 rule); V-JEPA 2 kNN (k=50) with a leave-one-recording-out memory; run on a Colab A100.

## Track 1

| Alarms | Policy | Recall | False alarms / h | Precision | 10th: recall / false/h | bicentennial: recall / false/h |
|---|---|---|---|---|---|---|
| all (HIGH + NORMAL) | merged | 0.93 (256/274) | 4.8 | 0.91 | 0.94 / 5.5 | 0.93 / 4.1 |
| all (HIGH + NORMAL) | on | 0.71 (83/117) | 3.7 | 0.81 | 0.78 / 4.4 | 0.65 / 3.1 |
| HIGH only | merged | 0.83 (228/274) | 2.1 | 0.95 | 0.80 / 1.7 | 0.85 / 2.5 |
| HIGH only | on | 0.65 (76/117) | 1.6 | 0.90 | 0.69 / 1.1 | 0.61 / 2.0 |

Levels: HIGH 92.6/h, 313/321 correct on labelled clips; NORMAL 15.4/h, 42/52 correct.

## CHECK queue (items for the operator)

| Queue | Items / h | Labelled items that are real | Real events added beyond the alarms | Recall with the queue |
|---|---|---|---|---|
| all CHECK items | 3.4 | 6/9 | +4 | 0.95 |
| kept by the VLM | 1.3 | 2/4 | +1 | 0.94 |
| kept by the VLM, flow fact in the prompt | 0.8 | 2/2 | +1 | 0.94 |

## Track 2

Alert time covered 99%; false alert time 0.6 min per hour (YOLO11m box bottoms in the area, >= 3 s, gaps <= 2 s).

## Speed (Colab A100)

Per 10-minute recording: YOLO11m 42 s, V-JEPA 2 55 s (median).

## What it shows

- **Pipeline v2 = E41 + the two E42 rules** (`pipelines/best/run.py`, now the defaults): the dwell rule (a vehicle on
  the rails >= 5 s, moving or not, is ON THE TRACKS; dwell alarms already covered by an ON stop alarm are dropped) and
  a 5 % too-close threshold for the areas beyond the tracks. Only Track 1 changes; detections, V-JEPA features, memories
  and Track 2 are the E41 runs (`python -m pipelines.best.run track1` + `score` per recording, on the Mac).
  `--dwell-s 0 --far-share 0.10` reproduces E41 exactly (checked on all 23 recordings).
- **Track 1:** 0.92 -> 0.93 recall (251 -> 256 of 274) for 3.7 -> 4.8 false alarms/h; on the tracks 0.68 -> 0.71
  (79 -> 83 of 117). HIGH only: 0.82 -> 0.83 at 1.3 -> 2.1/h. Same as the E42 mitigation test (`mitigations_results.md`).
- **CHECK queue:** 16 -> 13 items (3 items in 10th_DSCF0311 are now alarms); with the queue 0.95 recall.
- The 52 dwell alarms are marked `rule: dwell` in `alarms.json` and '(on the rails 5 s+, moving)' in the rendered
  videos. E41's outputs are kept in `data/best_pipeline/runs_e41_backup/` and `render_e41/`.
