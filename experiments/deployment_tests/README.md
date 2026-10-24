# Tests for a deployable system ("Tier 2", 2026-10-15)

Labels: `railway_crossing_stops_v4` (Track 1) and the verified Track 2 truth (`truth_v1`). All zones drawn by hand.

## #12 A normal view that can run live (`live_reference_results.md`)

"Empty" = YOLO sees no box touching the rail zone or too-close areas. No labels needed.

| Normal view | Needs | V-JEPA: AUC danger vs traffic | ResNet-18: same |
|---|---|---|---|
| 40 moments of the same video (old) | future frames | 0.66 | 0.84 |
| truth-clear seconds of other recordings (E29) | labels | 0.76 | 0.89 |
| YOLO-empty seconds of other recordings | earlier footage of the camera | 0.75 | 0.89 |
| YOLO-empty seconds of the past 5 min, same video | nothing (live) | 0.74 | 0.89 |

The labelled normal view can be replaced by a YOLO-empty one, even a rolling live one, at no loss.

## #7 Agreement between models as confidence levels (`confidence_levels_results.md`)

Track 1, merged policy, v4. HIGH = a YOLO alarm where V-JEPA or ResNet also says danger; NORMAL = YOLO only;
CHECK = V-JEPA danger without any YOLO alarm.

| Level | Alarms / h | Correct (on labelled clips) | Real events caught, cumulative |
|---|---|---|---|
| HIGH | 51 | 99% (192/193) | 0.87 |
| NORMAL | 4 | 56% (9/16) | 0.90 |
| CHECK | 15 | 20% (11/55) | 0.95 |

Nothing is dropped. HIGH alarms are almost always right. CHECK adds 14 real events YOLO misses, at about 12 wrong
alerts per hour, so it suits an operator queue rather than an alarm.

### Which model for CHECK (`check_queue_models.py`, `check_queue_models_results.md`, 2026-10-19)

HIGH and NORMAL unchanged; only the CHECK model is swapped (after E32).

| CHECK model | Items / h | Real events added | Per 10 items | Cumulative recall |
|---|---|---|---|---|
| logistic regression (above) | 14.6 | +14 | 2.5 | 0.95 |
| kNN k=25, threshold 0.5 | 11.9 | +13 | 2.9 | 0.95 |
| kNN k=50, threshold 0.6 | 6.9 | +14 | 5.4 | 0.95 |
| kNN k=25, memory from the other crossing only | 14.1 | +3 | 0.6 | 0.91 |

kNN finds the same events with half the items (settings chosen on this data). Its memory must come from the same camera
setup. 15–34% of its items fall at unlabelled moments.

## #11a Holding the Track 2 alert (`track2_hold_results.md`)

Alerts hardly flicker (1.08 alerts per real occupation). Holding them on longer only adds false alert time
(0 s: 0.7 min/h; 5 s: 5.1; 10 s: 8.3). No hold needed.

## #6 Night (`night_results.md`)

(a) Track 2 on the 6 night recordings:

| Detector | Occupied seconds found | Clear seconds flagged | Alert time covered | False alert (min/h) |
|---|---|---|---|---|
| YOLO11n 960, conf 0.25 (current) | 0.87 | 5% | 87% | 0.8 |
| YOLO11n 960, conf 0.10 | 0.94 | 11% | 95% | 3.0 |
| **YOLO11m 960, conf 0.25** | **0.97** | **4%** | **98%** | **0.6** |
| YOLO11m 1280, conf 0.25 | 0.93 | 4% | 94% | 0.4 |

(b) Glare in segmentation: YOLO11s-seg on the 459 night seconds labelled by hand. These over-represent hard cases:
many were picked where two models disagreed.

| Filter | Occupied found | Clear wrongly occupied |
|---|---|---|
| none | 0.81 | 43% |
| drop near-saturated pixels | 0.81 | 42% |
| **mask confidence >= 0.5** | **0.73** | **7%** |
| confidence + present 3 s in a row | 0.51 | 1% |

A larger detector solves most of the night gap for Track 2. For segmentation, a confidence cut removes most glare, at
some recall. Brightness and shape filters don't help.

## #8 Pasted debris (`debris_results.md`, examples in `data/tier2/debris/examples/`)

Real cardboard box (cut out with SAM) and rendered cone, tyre and rubbish bag. Sized by each camera's perspective
(70–124 px), placed on the rails at 3 depths, present for 8 s in a clear stretch. Grey on infrared night frames.
6 recordings: 10th day x2, 10th night x2, bicentennial night x2 (the bicentennial day recordings had no 14-s clear
stretch). 72 pastes, 6 controls.

| Detector | Detected (>= 3 s) | Day | Night | Far (~70 px) | Controls flagged |
|---|---|---|---|---|---|
| YOLO, vehicle classes (Track 2 rule) | 17% | 50% | 0% | 17% | 1/6 (a passing vehicle, not the object) |
| YOLO, any COCO class | 15% (box 44%) | 17% | 15% | 12% | 0/6 |
| YOLO11s-seg / SegFormer / Mask2Former not-ground | 3–4% | 4% | 2–4% | 0–4% | 0/6 |
| **V-JEPA 2 vs clear normal** | **92%** | 75% | 100% | 75% | 0/6 |
| **ResNet-18 vs clear normal** | **90%** | 79% | 96% | 71% | 0/6 |

Object detectors and segmentation models almost never see objects outside their classes. The "something changed
here" detectors find about 9 in 10 of them, by day and by night; they miss mainly small far objects and some daytime
cases. Caveats: rendered objects, and only 6 control stretches. The real false-alarm cost of this path is the CHECK
level in #7 (about 12 wrong alerts per hour).

## Not run (need input)

- **#9 Distance on the ground in metres:** needs a few real-world measurements per camera (e.g. lane width, stop-line
  to rail distance).
- **#10 Automatic zones:** needs the UTCRS rail-segmentation weights from Gael.

## #11b Fresh Track 2 test set (`track2_testset_results.md`)

345 random seconds, never labelled before, labelled by S. Chuprov (248 occupied, 97 clear). 4 seconds were relabelled
clear -> occupied on 2026-10-18: a car's body over the edge of the 10th too-close area. The original file is kept as
`data/occupancy_test_labels_original.json`.

| Method | Occupied found | Clear wrongly occupied | Accuracy | Night: found / wrongly occupied |
|---|---|---|---|---|
| automatic truth (truth_v1) | 1.00 | 2% | 99% | 1.00 / 2% |
| YOLO11n box bottoms (current Track 2 rule) | 0.96 | 4% | 96% | 0.83 / 0% |
| YOLO11m box bottoms | 1.00 | 5% | 99% | 1.00 / 2% |
| YOLO11s-seg / YOLO11m-seg / SegFormer-ADE | 0.99–1.00 | 2% | 99% | 0.98–1.00 / 0–2% |
| Mask2Former (things / not-ground) | 0.99 | 0% | 99% | 0.98 / 0% |
| other segmentation models | 0.97–0.98 | 1–5% | 97–99% | 0.89–1.00 |

- The automatic truth is 99% right on random seconds, which confirms the 1.7% audit.
- YOLO11m closes the night gap here too (0.83 -> 1.00).
- Change scores, AUC occupied vs clear: V-JEPA 0.87–0.92, ResNet-18 0.81–0.91.
