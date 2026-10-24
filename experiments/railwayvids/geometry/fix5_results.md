# E36: 3D boxes from the camera geometry, footprint = the box's bottom face

1361 stops fitted; median IoU of the projected box with the YOLO box 0.69; 84% with wheels used. Scored exactly as E8 / E16 (v4 labels, 3.8 h).

## On-track policy (alarm only on the tracks)

| Footprint | Recall | False/h | Precision | F1 | 10th: recall / false/h | bicentennial: recall / false/h |
|---|---|---|---|---|---|---|
| box (E8) | 0.73 (85/117) | 3.4 | 0.84 | 0.78 | 0.76 / 4.4 | 0.69 / 2.5 |
| 3D box, image rule | 0.61 (71/117) | 4.2 | 0.78 | 0.68 | 0.60 / 2.8 | 0.61 / 5.6 |
| 3D box, metric rule, too close <= 0.5 m | 0.62 (73/117) | 4.5 | 0.77 | 0.69 | 0.64 / 2.8 | 0.61 / 6.1 |
| 3D box, metric rule, too close <= 1.0 m | 0.62 (73/117) | 4.5 | 0.77 | 0.69 | 0.64 / 2.8 | 0.61 / 6.1 |
| 3D box, metric rule, too close <= 2.0 m | 0.62 (73/117) | 4.5 | 0.77 | 0.69 | 0.64 / 2.8 | 0.61 / 6.1 |
| 3D box image rule, or box | 0.74 (87/117) | 5.0 | 0.78 | 0.76 | 0.76 / 4.4 | 0.73 / 5.6 |
| 3D box metric <= 0.5 m, or box | 0.74 (87/117) | 5.6 | 0.76 | 0.75 | 0.76 / 4.4 | 0.73 / 6.6 |
| 3D box metric <= 1.0 m, or box | 0.74 (87/117) | 5.6 | 0.76 | 0.75 | 0.76 / 4.4 | 0.73 / 6.6 |
| 3D box metric <= 2.0 m, or box | 0.74 (87/117) | 5.6 | 0.76 | 0.75 | 0.76 / 4.4 | 0.73 / 6.6 |

## Merged policy (on the tracks or too close)

| Footprint | Recall | False/h | Precision | F1 | 10th: recall / false/h | bicentennial: recall / false/h |
|---|---|---|---|---|---|---|
| box (E8) | 0.90 (246/274) | 2.1 | 0.96 | 0.93 | 0.91 / 1.7 | 0.89 / 2.5 |
| 3D box, image rule | 0.86 (235/274) | 2.7 | 0.95 | 0.90 | 0.85 / 1.7 | 0.87 / 3.6 |
| 3D box, metric rule, too close <= 0.5 m | 0.55 (152/274) | 1.1 | 0.97 | 0.70 | 0.52 / 1.7 | 0.58 / 0.5 |
| 3D box, metric rule, too close <= 1.0 m | 0.62 (171/274) | 1.3 | 0.96 | 0.76 | 0.59 / 1.7 | 0.65 / 1.0 |
| 3D box, metric rule, too close <= 2.0 m | 0.80 (220/274) | 1.9 | 0.96 | 0.88 | 0.88 / 2.8 | 0.75 / 1.0 |
| 3D box image rule, or box | 0.90 (246/274) | 2.9 | 0.95 | 0.92 | 0.91 / 1.7 | 0.89 / 4.1 |
| 3D box metric <= 0.5 m, or box | 0.90 (246/274) | 2.1 | 0.96 | 0.93 | 0.91 / 1.7 | 0.89 / 2.5 |
| 3D box metric <= 1.0 m, or box | 0.90 (246/274) | 2.4 | 0.96 | 0.93 | 0.91 / 1.7 | 0.89 / 3.1 |
| 3D box metric <= 2.0 m, or box | 0.91 (248/274) | 2.9 | 0.95 | 0.93 | 0.93 / 2.8 | 0.89 / 3.1 |


## What it shows

- **Calibration from the crossing itself works.** The rails and the joints between the concrete crossing panels are two
  road directions at right angles; their vanishing points give the horizon and the focal length. Per recording the
  focal length is consistent (10th 1039-1099 px, bicentennial day 1159-1219, night 1055-1071), and at the 10th it
  matches an independent estimate from poles (1035). The rail gauge gives the camera height: 10th 2.6-2.7 m (day and
  night agree), bicentennial 2.0-2.2 m. Car sizes agree at the 10th (3.0-3.2 m) but not at bicentennial (1.6 m by day,
  an implausible 0.8 m at night).
- **The 3D-box footprint does not beat the E8 box.** With the rail-gauge heights: merged recall 0.86 alone, 0.90-0.91 with
  "or box" (E8 0.90 at 2.1/h); on-track 0.61 alone, 0.74 with "or box" at 5.0/h (E8 0.73 at 3.4/h).
- **It is sensitive to the calibration.** An earlier calibration (poles for the vertical, car-size heights) gave merged
  0.93 at 2.7/h for "3D or box" (+8 events): the gain comes and goes with choices that are equally defensible, so it is
  not a result.
- **Where it fails** (fitted boxes checked by eye): at the 10th, on-track misses are cars just over the far rail where the
  drawn zone is narrow; the footprint ends a few decimetres short. At bicentennial, vehicles near the camera are cut off
  by the image edge and the boxes fit poorly (median IoU 0.69 overall with the gauge heights, 0.84-0.86 at the 10th).
- **Metric "too close" in metres** works only with a 2 m margin (merged 0.80 alone) and loses recall below that.
- **Worth keeping:** the calibration (top-down views, distances in metres, measurement-free) for later uses such as
  speed, queue length or a fixed-distance warning zone. As the stop footprint, the E8 box stays.
