# E41: the best pipeline end to end (pipelines/best/run.py), all recordings

23 recordings, 3.77 h, v4 labels and Track 2 truth. YOLO11m 960 px 5 fps; hand-drawn zones (E39 rule); V-JEPA 2 kNN (k=50) with a leave-one-recording-out memory; run on a Colab A100.

## Track 1

| Alarms | Policy | Recall | False alarms / h | Precision | 10th: recall / false/h | bicentennial: recall / false/h |
|---|---|---|---|---|---|---|
| all (HIGH + NORMAL) | merged | 0.92 (251/274) | 3.7 | 0.93 | 0.91 / 3.9 | 0.92 / 3.6 |
| all (HIGH + NORMAL) | on | 0.68 (79/117) | 2.7 | 0.87 | 0.75 / 3.9 | 0.61 / 1.5 |
| HIGH only | merged | 0.82 (225/274) | 1.3 | 0.97 | 0.79 / 0.6 | 0.85 / 2.0 |
| HIGH only | on | 0.62 (73/117) | 1.1 | 0.94 | 0.67 / 1.1 | 0.58 / 1.0 |

Levels: HIGH 80.4/h, 275/280 correct on labelled clips; NORMAL 11.7/h, 33/42 correct.

## CHECK queue (items for the operator)

| Queue | Items / h | Labelled items that are real | Real events added beyond the alarms | Recall with the queue |
|---|---|---|---|---|
| all CHECK items | 4.2 | 6/11 | +4 | 0.93 |
| kept by the VLM | 2.1 | 2/6 | +1 | 0.92 |
| kept by the VLM, flow fact in the prompt | 1.6 | 2/4 | +1 | 0.92 |

## Track 2

Alert time covered 99%; false alert time 0.6 min per hour (YOLO11m box bottoms in the area, >= 3 s, gaps <= 2 s).

## Speed (Colab A100)

Per 10-minute recording: YOLO11m 42 s, V-JEPA 2 55 s (median).

## What it shows

- **The pipeline reproduces its parts.** YOLO11m + hand-drawn zones: Track 1 0.92 at 3.7 false alarms/h (YOLO11n in E39:
  0.91 at 3.2); on the tracks 0.68 at 2.7/h. HIGH alarms are 98% correct (275 of 280 labelled), NORMAL 79%.
- **CHECK queue:** 4.2 items/h, 6 of 11 labelled items real, +4 events -> recall 0.93.
- **Track 2:** 99% of the occupied time at 0.6 false minutes per hour.
- **The VLM as a filter loses events, with or without the flow fact.** Kept by the VLM: 2.1 items/h, +1 event; with the
  measured 'longest time a vehicle stood still' in the prompt: 1.6 items/h, +1 event. The model follows the fact (two
  items changed to 'passing' when the fact said 0 s). Description only, as in E33.
- **GPU:** every run recorded device cuda, NVIDIA A100-SXM4-40GB, 2.3 GB peak; live nvidia-smi showed the python process
  on the GPU (35-39% utilisation; CPU video decoding is the bottleneck). 10 minutes of video in ~1.5 minutes
  (YOLO11m 42 s, V-JEPA 2 55 s).
- **Operations:** one Colab connection drop during a file join and a burst of failed part uploads were handled by
  restarting the driver (it skips finished work); the RAFT step first ran out of memory on long items and now works
  in batches of 16 frames.
