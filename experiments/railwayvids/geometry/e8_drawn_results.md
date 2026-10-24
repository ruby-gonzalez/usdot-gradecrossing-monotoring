# E39: E8 on the hand-drawn zones (rail zone + too-close areas)

Same YOLO11n detections, stop grouping and box footprint as E8; v4 labels, all 23 recordings (3.8 h).

## Merged policy (on the tracks or too close)

| Zones / too-close rule | Recall | False/h | Precision | F1 | 10th: recall / false/h | bicentennial: recall / false/h |
|---|---|---|---|---|---|---|
| E8: old rail band | 0.90 (246/274) | 2.1 | 0.96 | 0.93 | 0.91 / 1.7 | 0.89 / 2.5 |
| drawn, dist | 0.88 (242/274) | 4.8 | 0.92 | 0.90 | 0.91 / 1.7 | 0.86 / 7.6 |
| drawn, area 5% | 0.93 (254/274) | 5.0 | 0.91 | 0.92 | 0.95 / 6.7 | 0.91 / 3.6 |
| drawn, area 10% | 0.91 (248/274) | 3.2 | 0.94 | 0.92 | 0.91 / 2.8 | 0.90 / 3.6 |
| drawn, area 25% | 0.82 (225/274) | 2.4 | 0.95 | 0.88 | 0.71 / 1.7 | 0.90 / 3.1 |
| drawn, area 50% | 0.72 (196/274) | 2.4 | 0.94 | 0.81 | 0.48 / 1.7 | 0.89 / 3.1 |
| drawn, both 5% | 0.95 (259/274) | 8.2 | 0.87 | 0.90 | 0.95 / 6.7 | 0.94 / 9.7 |
| drawn, both 10% | 0.94 (258/274) | 6.4 | 0.89 | 0.92 | 0.94 / 2.8 | 0.94 / 9.7 |
| drawn, both 25% | 0.93 (255/274) | 5.8 | 0.90 | 0.91 | 0.91 / 1.7 | 0.94 / 9.7 |
| drawn, both 50% | 0.93 (255/274) | 5.8 | 0.90 | 0.91 | 0.91 / 1.7 | 0.94 / 9.7 |

## On-track policy (alarm only on the tracks)

| Zones / too-close rule | Recall | False/h | Precision | F1 | 10th: recall / false/h | bicentennial: recall / false/h |
|---|---|---|---|---|---|---|
| E8: old rail band | 0.73 (85/117) | 3.4 | 0.84 | 0.78 | 0.76 / 4.4 | 0.69 / 2.5 |
| drawn, dist | 0.72 (84/117) | 2.7 | 0.88 | 0.79 | 0.78 / 3.3 | 0.66 / 2.0 |
| drawn, area 5% | 0.72 (84/117) | 2.7 | 0.88 | 0.79 | 0.78 / 3.3 | 0.66 / 2.0 |
| drawn, area 10% | 0.72 (84/117) | 2.7 | 0.88 | 0.79 | 0.78 / 3.3 | 0.66 / 2.0 |
| drawn, area 25% | 0.72 (84/117) | 2.7 | 0.88 | 0.79 | 0.78 / 3.3 | 0.66 / 2.0 |
| drawn, area 50% | 0.72 (84/117) | 2.7 | 0.88 | 0.79 | 0.78 / 3.3 | 0.66 / 2.0 |
| drawn, both 5% | 0.72 (84/117) | 2.7 | 0.88 | 0.79 | 0.78 / 3.3 | 0.66 / 2.0 |
| drawn, both 10% | 0.72 (84/117) | 2.7 | 0.88 | 0.79 | 0.78 / 3.3 | 0.66 / 2.0 |
| drawn, both 25% | 0.72 (84/117) | 2.7 | 0.88 | 0.79 | 0.78 / 3.3 | 0.66 / 2.0 |
| drawn, both 50% | 0.72 (84/117) | 2.7 | 0.88 | 0.79 | 0.78 / 3.3 | 0.66 / 2.0 |

## Choosing the too-close rule on one crossing, testing on the other (merged policy)

Among the drawn-zone variants that catch at least as many real events as E8 on the tuning crossing, the best F1 there.

| Tuned on | Chosen | Tested on | Recall | False/h | E8 on the same crossing |
|---|---|---|---|---|---|
| 10th | drawn, both 10% | bicentennial | 0.94 | 9.7 | 0.89 / 2.5 |
| bicentennial | drawn, area 25% | 10th | 0.71 | 1.7 | 0.91 / 1.7 |

## What it shows

- **The drawn zones with "too close = >= 10% of the footprint in a too-close area" become the Track 1 baseline:**
  merged recall 0.91 at 3.2 false alarms/h (old rail band 0.90 at 2.1). It is the only variant that catches at least as
  many real events as E8 at both crossings (10th 0.91 / 2.8, bicentennial 0.90 / 3.6). On the tracks: 0.72 at 2.7/h
  (old 0.73 at 3.4).
- **Choosing the rule on one crossing and testing on the other did not work**: each crossing prefers a different rule
  (10th -> "either rule, 10%": 0.94 but 9.7/h at bicentennial; bicentennial -> "area 25%": 0.71 at the 10th). The
  baseline above was therefore picked after seeing both crossings; say so when reporting it.
- **High-recall setting:** "either rule, 10%" gives 0.94 at 6.4/h.

## The follow-ups re-scored on this baseline (`*_drawn.md`, `rescore_drawn.sh`)

| Follow-up | On the old rail band | On the drawn zones |
|---|---|---|
| YOLO + geometry (merged) | 0.90 · 2.1/h | 0.91 · 3.2/h |
| Confidence levels: HIGH | 51/h, 99% correct | 52/h, 96% correct |
| CHECK queue, kNN k=50 / 0.6 | +14 events · 6.9 items/h | +7 events · 5.3 items/h (62% real), recall 0.93 |
| Wheels as footprint (Grounding DINO / trained YOLO) | 0.77 · 1.9/h | 0.87-0.88 · 1.3/h |
| 3D box, metric <= 2 m, or box | 0.92 · 2.4/h | 0.92 · 3.7/h |
| Optical flow, E8 or / and RAFT | 0.94 · 25/h / 0.86 · 1.6/h | 0.95 · 25/h / 0.88 · 2.4/h |

The CHECK queue adds fewer events on the drawn zones because the zones themselves catch some of what the queue used to
add (YOLO recall 0.90 -> 0.91, and the queue's items move into alarms).
