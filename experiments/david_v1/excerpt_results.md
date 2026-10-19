# E20 (excerpts): David's two-stage pipeline, four alarm-hold rules

COCO YOLO11n (David's fine-tuned weights not available), his default settings (3 s thresholds, 5000 px debris, YOLO every 5 frames), our E8 zones. Each excerpt is run as its own video, as David's notebook does (MOG2 learns the first 300 frames = 10 s). Alarm = ALARM status; an event counts as caught if an alarm overlaps it (1 s tolerance).

## 10th_DSCF0320, 280-545 s (4.4 min)

| Clip | Label | A as shipped | B latch off | C hold until clear | D hold + grace | YOLO geometry (E8) |
|---|---|---|---|---|---|---|
| c059_10th_DSCF0320 (280-287 s) | near_unspecified | - | - | - | alarm | - |
| c060_10th_DSCF0320 (319-406 s) | on_track_full | **caught** | **caught** | **caught** | **caught** | **caught** |
| y018_10th_DSCF0320 (404-420 s) | on_track_full | **caught** | **caught** | **caught** | **caught** | **caught** |
| c061_10th_DSCF0320 (431-438 s) | moving_normal | false alarm | ok | ok | false alarm | ok |
| y019_10th_DSCF0320 (480-485 s) | near_foul_zone | **caught** | missed | missed | missed | **caught** |
| 10th_ontracks_clip1 (512-524 s) | on_track_full | **caught** | **caught** | **caught** | **caught** | **caught** |
| y020_10th_DSCF0320 (531-543 s) | on_track_full | **caught** | **caught** | **caught** | **caught** | **caught** |
| y021_10th_DSCF0320 (542-548 s) | on_track_full | **caught** | missed | **caught** | **caught** | **caught** |

| Rule | Alarm episodes | Share of time in ALARM | ALARM time outside alarm-worthy events | Started by vehicle / debris |
|---|---|---|---|---|
| A as shipped | 10 | 68% | 58 s (22% of the excerpt) | 22 / 5 |
| B latch off | 8 | 43% | 23 s (9% of the excerpt) | 8 / 0 |
| C hold until clear | 2 | 55% | 30 s (11% of the excerpt) | 2 / 0 |
| D hold + grace | 4 | 72% | 73 s (28% of the excerpt) | 2 / 2 |
| YOLO geometry (E8) | 7 | 51% | 29 s (11% of the excerpt) | vehicle only |

## 10th_DSCF0348, 0-200 s (3.3 min)

| Clip | Label | A as shipped | B latch off | C hold until clear | D hold + grace | YOLO geometry (E8) |
|---|---|---|---|---|---|---|
| c075_10th_DSCF0348 (2-10 s) | on_track_partial | **caught** | **caught** | **caught** | **caught** | **caught** |
| c076_10th_DSCF0348 (14-18 s) | unsure | alarm | - | - | - | - |
| c077_10th_DSCF0348 (29-33 s) | unsure | alarm | - | - | - | - |
| c078_10th_DSCF0348 (53-57 s) | moving_normal | false alarm | ok | ok | ok | ok |
| c079_10th_DSCF0348 (122-126 s) | near_foul_zone | **caught** | **caught** | **caught** | **caught** | **caught** |
| y025_10th_DSCF0348 (125-133 s) | near_foul_zone | **caught** | **caught** | **caught** | **caught** | **caught** |
| y026_10th_DSCF0348 (131-141 s) | near_unspecified | alarm | alarm | alarm | alarm | alarm |
| y027_10th_DSCF0348 (141-151 s) | near_unspecified | alarm | alarm | alarm | alarm | alarm |
| c080_10th_DSCF0348 (151-161 s) | near_foul_zone | **caught** | missed | **caught** | **caught** | missed |
| 10th_ontracks_clip6 (185-196 s) | on_track_full | **caught** | **caught** | **caught** | **caught** | **caught** |

| Rule | Alarm episodes | Share of time in ALARM | ALARM time outside alarm-worthy events | Started by vehicle / debris |
|---|---|---|---|---|
| A as shipped | 16 | 73% | 106 s (53% of the excerpt) | 29 / 1 |
| B latch off | 10 | 36% | 50 s (25% of the excerpt) | 10 / 0 |
| C hold until clear | 3 | 59% | 76 s (38% of the excerpt) | 3 / 0 |
| D hold + grace | 3 | 63% | 80 s (40% of the excerpt) | 3 / 0 |
| YOLO geometry (E8) | 6 | 46% | 68 s (34% of the excerpt) | vehicle only |

## bicentennial_DSCF0015, 370-600 s (3.8 min)

| Clip | Label | A as shipped | B latch off | C hold until clear | D hold + grace | YOLO geometry (E8) |
|---|---|---|---|---|---|---|
| bicentennial_ontracks_clip5 (404-415 s) | on_track_full | **caught** | **caught** | **caught** | **caught** | **caught** |
| c135_bicentennial_DSCF0015 (505-509 s) | moving_normal | false alarm | ok | false alarm | false alarm | ok |
| c136_bicentennial_DSCF0015 (581-594 s) | near_foul_zone | **caught** | **caught** | **caught** | **caught** | **caught** |
| c137_bicentennial_DSCF0015 (595-600 s) | on_track_partial | **caught** | **caught** | **caught** | **caught** | **caught** |

| Rule | Alarm episodes | Share of time in ALARM | ALARM time outside alarm-worthy events | Started by vehicle / debris |
|---|---|---|---|---|
| A as shipped | 11 | 67% | 128 s (56% of the excerpt) | 25 / 1 |
| B latch off | 3 | 42% | 76 s (33% of the excerpt) | 3 / 0 |
| C hold until clear | 2 | 61% | 116 s (51% of the excerpt) | 2 / 0 |
| D hold + grace | 2 | 61% | 116 s (51% of the excerpt) | 2 / 0 |
| YOLO geometry (E8) | 3 | 41% | 74 s (32% of the excerpt) | vehicle only |

## bicentennial_DSCF0066, 220-420 s (3.3 min)

| Clip | Label | A as shipped | B latch off | C hold until clear | D hold + grace | YOLO geometry (E8) |
|---|---|---|---|---|---|---|
| c197_bicentennial_DSCF0066 (242-247 s) | moving_normal | ok | ok | ok | false alarm | ok |
| bicentennial_ontracks_clip13 (275-286 s) | on_track_full | **caught** | **caught** | **caught** | **caught** | **caught** |
| c199_bicentennial_DSCF0066 (324-328 s) | moving_normal | false alarm | false alarm | false alarm | false alarm | ok |
| c200_bicentennial_DSCF0066 (377-382 s) | on_track_slow_long | **caught** | **caught** | **caught** | **caught** | missed |
| bicentennial_ontracks_clip14 (384-396 s) | on_track_full | **caught** | **caught** | **caught** | **caught** | **caught** |
| c202_bicentennial_DSCF0066 (416-420 s) | moving_normal | false alarm | ok | false alarm | false alarm | ok |

| Rule | Alarm episodes | Share of time in ALARM | ALARM time outside alarm-worthy events | Started by vehicle / debris |
|---|---|---|---|---|
| A as shipped | 2 | 73% | 112 s (56% of the excerpt) | 2 / 5 |
| B latch off | 9 | 50% | 72 s (36% of the excerpt) | 3 / 7 |
| C hold until clear | 2 | 72% | 111 s (55% of the excerpt) | 0 / 2 |
| D hold + grace | 3 | 74% | 114 s (57% of the excerpt) | 0 / 3 |
| YOLO geometry (E8) | 2 | 14% | 18 s (9% of the excerpt) | vehicle only |

## All four excerpts together

| Rule | Alarm-worthy clips caught | Safe clips with a false alarm | Share of time in ALARM | ALARM time outside alarm-worthy events |
|---|---|---|---|---|
| A as shipped | 17/17 | 5/6 | 70% | 6.7 min (45%) |
| B latch off | 14/17 | 1/6 | 43% | 3.7 min (25%) |
| C hold until clear | 16/17 | 3/6 | 61% | 5.5 min (37%) |
| D hold + grace | 16/17 | 5/6 | 67% | 6.4 min (43%) |
| YOLO geometry (E8) | 15/17 | 0/6 | 39% | 3.2 min (21%) |
