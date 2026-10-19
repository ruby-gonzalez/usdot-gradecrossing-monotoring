# Track 2 on all 3.8 h: crossing OCCUPIED against the verified truth

13565 seconds (3.77 h) over 23 recordings. Truth sources: hand 600, reviewed 581, agreed (YOLO11s-seg = SegFormer) 12384, unresolved 0. The area is occupied 74% of the time.
Estimated error of the agreed part (audit): 1.7% (95% CI 0.7-3.9%).

Truth: 224 alert episodes, 50 per hour; alert time = 44 min per hour.

## Fixed-rule methods

| Method | Frame recall | Frame precision | Clear seconds flagged | Alert time covered | False alert time (min/h) | Alert episodes caught | Alerts/h | Median latency |
|---|---|---|---|---|---|---|---|---|
| yolo_foot5 | 0.96 | 0.98 | 6% | 97% | 0.7 | 96% (224) | 63 | 0 s |
| yolo_box | 0.97 | 0.96 | 12% | 97% | 1.8 | 96% (224) | 61 | 0 s |
| track1_stop | 0.52 | 0.99 | 2% | 50% | 0.2 | 38% (224) | 38 | 5 s |

## Class-agnostic change scores (threshold set on one crossing, applied to the other)

| Method | AUC (all seconds) | Tested on | Frame recall | Clear seconds flagged | Alert time covered | False alert time (min/h) | Alert episodes caught |
|---|---|---|---|---|---|---|---|
| occupancy_changed | 0.89 | bicentennial (set on 10th) | 0.97 | 48% | 97% | 5.4 | 91% (102) |
| occupancy_changed | 0.89 | 10th (set on bicentennial) | 0.91 | 39% | 90% | 6.7 | 100% (122) |
| pixel | 0.84 | bicentennial (set on 10th) | 0.99 | 57% | 99% | 6.5 | 98% (102) |
| pixel | 0.84 | 10th (set on bicentennial) | 0.79 | 49% | 78% | 9.3 | 79% (122) |
| resnet_cos | 0.92 | bicentennial (set on 10th) | 0.98 | 50% | 97% | 5.6 | 93% (102) |
| resnet_cos | 0.92 | 10th (set on bicentennial) | 0.88 | 31% | 87% | 6.1 | 89% (122) |
| vjepa | 0.89 | bicentennial (set on 10th) | 1.00 | 68% | 100% | 8.4 | 100% (102) |
| vjepa | 0.89 | 10th (set on bicentennial) | 0.81 | 29% | 79% | 5.7 | 94% (122) |

## By lighting (yolo_foot5)

| Lighting | Frame recall | Clear seconds flagged | Alert time covered | False alert time (min/h) |
|---|---|---|---|---|
| day (14 rec.) | 0.99 | 9% | 99% | 0.7 |
| dusk (3 rec.) | 0.99 | 3% | 99% | 0.5 |
| night (6 rec.) | 0.87 | 5% | 87% | 0.8 |
