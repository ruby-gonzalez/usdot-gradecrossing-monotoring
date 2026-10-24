# E37: wheels as the footprint, detections detections_yolo.json

1362 stops near the zone, 3 crops each. Stops with at least one wheel kept: score >= 0.25: 1176 (86%, median 2 wheels), score >= 0.40: 1065 (78%, median 2 wheels), score >= 0.55: 913 (67%, median 1 wheels). Other stops keep the E8 box footprint. Scored exactly as E8 / E16 (v4 labels, 3.8 h).

## On-track policy (alarm only on the tracks)

| Footprint | Recall | False/h | Precision | F1 | 10th: recall / false/h | bicentennial: recall / false/h |
|---|---|---|---|---|---|---|
| box (E8) | 0.73 (85/117) | 3.4 | 0.84 | 0.78 | 0.76 / 4.4 | 0.69 / 2.5 |
| wheels, score >= 0.25 (box if none) | 0.58 (68/117) | 1.9 | 0.89 | 0.70 | 0.62 / 2.8 | 0.55 / 1.0 |
| wheels, score >= 0.40 (box if none) | 0.58 (68/117) | 1.9 | 0.89 | 0.70 | 0.62 / 2.8 | 0.55 / 1.0 |
| wheels, score >= 0.55 (box if none) | 0.58 (68/117) | 1.9 | 0.89 | 0.70 | 0.62 / 2.8 | 0.55 / 1.0 |
| wheels or box, score >= 0.25 | 0.75 (88/117) | 4.0 | 0.83 | 0.79 | 0.76 / 5.0 | 0.74 / 3.1 |
| wheels or box, score >= 0.40 | 0.75 (88/117) | 4.0 | 0.83 | 0.79 | 0.76 / 5.0 | 0.74 / 3.1 |
| wheels or box, score >= 0.55 | 0.74 (87/117) | 4.0 | 0.82 | 0.78 | 0.76 / 5.0 | 0.73 / 3.1 |

## Merged policy (on the tracks or too close)

| Footprint | Recall | False/h | Precision | F1 | 10th: recall / false/h | bicentennial: recall / false/h |
|---|---|---|---|---|---|---|
| box (E8) | 0.90 (246/274) | 2.1 | 0.96 | 0.93 | 0.91 / 1.7 | 0.89 / 2.5 |
| wheels, score >= 0.25 (box if none) | 0.78 (214/274) | 1.6 | 0.97 | 0.86 | 0.68 / 1.7 | 0.86 / 1.5 |
| wheels, score >= 0.40 (box if none) | 0.78 (214/274) | 1.9 | 0.96 | 0.86 | 0.67 / 1.7 | 0.87 / 2.0 |
| wheels, score >= 0.55 (box if none) | 0.78 (213/274) | 1.9 | 0.96 | 0.86 | 0.66 / 1.7 | 0.87 / 2.0 |
| wheels or box, score >= 0.25 | 0.90 (246/274) | 2.1 | 0.96 | 0.93 | 0.91 / 1.7 | 0.89 / 2.5 |
| wheels or box, score >= 0.40 | 0.90 (246/274) | 2.1 | 0.96 | 0.93 | 0.91 / 1.7 | 0.89 / 2.5 |
| wheels or box, score >= 0.55 | 0.90 (246/274) | 2.1 | 0.96 | 0.93 | 0.91 / 1.7 | 0.89 / 2.5 |

## What it shows

- **The detector** (`experiments/wheel_detector/train_wheels_colab.py`): YOLO11s fine-tuned on 12,000 Open Images V7
  pictures with "Wheel" / "Tire" boxes (67,540 boxes, one class), 40 epochs on a Colab L4 (~70 min, ~2 compute units).
  Open Images validation (1,000 pictures): precision 0.88, recall 0.61, mAP50 0.69, mAP50-95 0.48. Weights:
  `weights/yolo11s_wheels_oi.pt`.
- **On our footage** (checked by eye on the 8 hard frames of the E35 pilot): it finds both visible wheels of most cars,
  far ones too, at night and on cars cut off by the image edge, at 0.5-0.9 confidence; it also fires on round traffic
  signal lamps. Wheels on 86% of the stops (Grounding DINO 94%).
- **Speed:** 48 ms per crop on the Mac CPU (59 ms on the Mac GPU), against about 9 s for Grounding DINO tiny on the
  CPU: about 190x faster, fast enough to run on every stop on an edge device.
- **Track 1 result: the same as Grounding DINO** (wheels alone: on-track 0.58, merged 0.78; wheels or box: 0.75 / 0.90).
  The limit is the idea (visible wheels are the camera-side edge of the footprint, E35), not the detector.
- **Uses:** a fast part detector for later geometry (vehicle direction from two wheels, the ground line of cut-off cars),
  and a cheap check that a stopped "vehicle" box really is a vehicle (wheels present).
