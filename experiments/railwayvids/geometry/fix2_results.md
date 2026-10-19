# E17: Fix 2 - redrawn zones

Zones drawn by S. Chuprov on the anchor recording of each camera setup (`data/zones_v2/zones_v2_drawn.json`), transferred to all 23 recordings. E8 detections, stop grouping and box footprint; continuous 3.8 h, scored as E8.

## On-track policy

| Zones | Recall | False/h | Precision | F1 | 10th: recall / false/h | bicentennial: recall / false/h |
|---|---|---|---|---|---|---|
| E8 zones (old) | 0.75 (76/102) | 3.4 | 0.83 | 0.78 | 0.79 / 4.4 | 0.70 / 2.5 |
| 2a: new rail zone | 0.78 (80/102) | 2.4 | 0.88 | 0.83 | 0.81 / 3.3 | 0.76 / 1.5 |
| 2b: old rail zone + too-close areas | 0.75 (76/102) | 3.4 | 0.83 | 0.78 | 0.79 / 4.4 | 0.70 / 2.5 |
| 2a + 2b: new rail zone + too-close areas | 0.78 (80/102) | 2.4 | 0.88 | 0.83 | 0.81 / 3.3 | 0.76 / 1.5 |

## Merged policy (on the tracks OR too close)

| Zones | Recall | False/h | Precision | F1 | 10th: recall / false/h | bicentennial: recall / false/h |
|---|---|---|---|---|---|---|
| E8 zones (old) | 0.93 (158/169) | 5.3 | 0.88 | 0.91 | 0.93 / 5.0 | 0.94 / 5.6 |
| 2a: new rail zone | 0.93 (158/169) | 5.8 | 0.87 | 0.90 | 0.93 / 5.0 | 0.94 / 6.6 |
| 2b: old rail zone + too-close areas | 0.95 (161/169) | 6.1 | 0.86 | 0.91 | 0.95 / 8.9 | 0.96 / 3.6 |
| 2a + 2b: new rail zone + too-close areas | 0.95 (161/169) | 6.1 | 0.86 | 0.91 | 0.95 / 8.9 | 0.96 / 3.6 |

Audited errors fixed by 2a: new rail zone: FA - Geometry: vehicle waiting on the far approach / cross road next t 1/13; miss_merged - Timing: stop shorter than ~3-4 s, or the stop starts at the ver 1/3; miss_on - Geometry: drawn zone ends before the far rail, where vehicles sto 1/7; miss_on - Geometry: vehicle near the camera; box cut off at the image edge  3/11; miss_on - Timing: stop shorter than ~3-4 s, or the stop starts at the ver 1/4

Audited errors fixed by 2b: old rail zone + too-close areas: FA - Geometry: vehicle waiting on the far approach / cross road next t 5/13; miss_merged - Geometry: drawn zone ends before the far rail, where vehicles sto 1/1; miss_merged - Geometry: vehicle near the camera; box cut off at the image edge  2/3

Audited errors fixed by 2a + 2b: new rail zone + too-close areas: FA - Geometry: vehicle waiting on the far approach / cross road next t 5/13; miss_merged - Geometry: drawn zone ends before the far rail, where vehicles sto 1/1; miss_merged - Geometry: vehicle near the camera; box cut off at the image edge  2/3; miss_on - Geometry: drawn zone ends before the far rail, where vehicles sto 1/7; miss_on - Geometry: vehicle near the camera; box cut off at the image edge  3/11; miss_on - Timing: stop shorter than ~3-4 s, or the stop starts at the ver 1/4


## Follow-up: how much of the footprint must lie in a too-close area (merged policy, new rail zone)

New 10th false alarms with the 5 % rule: all 8 are cars waiting behind the stop line of the right-hand road; their
large boxes clip the top-right corner of too-close area 1. Overlap threshold (chosen after seeing these results, so
optimistic):

| Too-close rule | Merged recall | False/h | F1 | 10th: recall / false/h | bicentennial: recall / false/h |
|---|---|---|---|---|---|
| E8: within 0.75 box-heights of the zone | 0.93 (158/169) | 5.3 | 0.91 | 0.93 / 5.0 | 0.94 / 5.6 |
| too-close area, footprint overlap >= 5% | 0.95 (161/169) | 6.1 | 0.91 | 0.95 / 8.9 | 0.96 / 3.6 |
| too-close area, >= 25% | 0.92 (155/169) | 3.2 | 0.92 | 0.86 / 3.3 | 0.96 / 3.1 |
| too-close area, >= 50% | 0.83 (141/169) | 2.9 | 0.87 | 0.67 / 2.8 | 0.96 / 3.1 |
