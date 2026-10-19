# Tier 2 #6: night

## (a) Track 2 at night: detector settings

Night recordings: 10th_DSCF0270, 10th_DSCF0302, 10th_DSCF0304, bicentennial_DSCF0064, bicentennial_DSCF0066, bicentennial_DSCF0069.

| Detector | Occupied seconds found | Clear seconds flagged | Alert time covered | False alert time (min/h) |
|---|---|---|---|---|
| n960_c25 | 0.87 | 5% | 87% | 0.8 |
| n960_c10 | 0.94 | 11% | 95% | 3.0 |
| m960_c25 | 0.97 | 4% | 98% | 0.6 |
| m1280_c25 | 0.93 | 4% | 94% | 0.4 |

## (b) Glare filter for segmentation (YOLO11s-seg), night seconds labelled by hand

459 night seconds: 255 occupied, 204 clear.

| Filter | Occupied found | Clear wrongly occupied | + steady over 3 s: occupied found | + steady: clear wrongly occupied |
|---|---|---|---|---|
| none | 0.81 | 43% (87) | 0.60 | 11% (23) |
| bright | 0.81 | 42% (85) | 0.60 | 11% (22) |
| conf | 0.73 | 7% (14) | 0.51 | 1% (3) |
| shape | 0.80 | 43% (87) | 0.59 | 11% (23) |
| bright + conf | 0.73 | 6% (13) | 0.51 | 1% (2) |
| bright + conf + shape | 0.71 | 6% (13) | 0.50 | 1% (2) |

