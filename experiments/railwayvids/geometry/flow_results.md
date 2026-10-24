# E38: optical-flow stillness instead of / next to E8's box-overlap check

Flow methods scored: farneback, farneback_short, raft. Same YOLO11n detections (5 fps), same footprint rule and scoring as E8 (v4 labels, 3.8 h).

- farneback: inside E8 stops, the box flow (75th percentile) is below 0.05 / 0.1 / 0.2 box-heights per second on 58% / 65% / 73% of the frames
- farneback_short: inside E8 stops, the box flow (75th percentile) is below 0.05 / 0.1 / 0.2 box-heights per second on 52% / 60% / 67% of the frames
- raft: inside E8 stops, the box flow (75th percentile) is below 0.05 / 0.1 / 0.2 box-heights per second on 74% / 76% / 78% of the frames

## Merged policy (on the tracks or too close)

| Stop finder | Recall | False/h | Precision | F1 | 10th: recall / false/h | bicentennial: recall / false/h |
|---|---|---|---|---|---|---|
| box (E8) | 0.90 (246/274) | 2.1 | 0.96 | 0.93 | 0.91 / 1.7 | 0.89 / 2.5 |
| farneback, tau 0.05: flow | 0.77 (212/274) | 17.0 | 0.80 | 0.78 | 0.74 / 22.2 | 0.80 / 12.2 |
| farneback, tau 0.05: E8 or flow | 0.94 (257/274) | 17.8 | 0.76 | 0.84 | 0.95 / 21.6 | 0.93 / 14.2 |
| farneback, tau 0.05: E8 and flow | 0.79 (216/274) | 1.1 | 0.98 | 0.87 | 0.79 / 1.7 | 0.78 / 0.5 |
| farneback, tau 0.1: flow | 0.81 (222/274) | 18.0 | 0.79 | 0.80 | 0.79 / 24.4 | 0.83 / 12.2 |
| farneback, tau 0.1: E8 or flow | 0.94 (258/274) | 18.8 | 0.75 | 0.83 | 0.96 / 23.8 | 0.93 / 14.2 |
| farneback, tau 0.1: E8 and flow | 0.84 (229/274) | 1.3 | 0.97 | 0.90 | 0.85 / 1.7 | 0.82 / 1.0 |
| farneback, tau 0.2: flow | 0.85 (233/274) | 20.7 | 0.78 | 0.81 | 0.80 / 28.3 | 0.89 / 13.7 |
| farneback, tau 0.2: E8 or flow | 0.94 (258/274) | 21.2 | 0.72 | 0.82 | 0.96 / 27.7 | 0.93 / 15.3 |
| farneback, tau 0.2: E8 and flow | 0.85 (234/274) | 1.3 | 0.97 | 0.91 | 0.86 / 1.7 | 0.85 / 1.0 |
| farneback_short, tau 0.05: flow | 0.75 (205/274) | 14.3 | 0.82 | 0.78 | 0.69 / 17.7 | 0.79 / 11.2 |
| farneback_short, tau 0.05: E8 or flow | 0.94 (257/274) | 15.1 | 0.79 | 0.86 | 0.95 / 17.2 | 0.93 / 13.2 |
| farneback_short, tau 0.05: E8 and flow | 0.77 (212/274) | 1.1 | 0.98 | 0.86 | 0.74 / 1.7 | 0.80 / 0.5 |
| farneback_short, tau 0.1: flow | 0.79 (217/274) | 17.2 | 0.81 | 0.80 | 0.78 / 22.7 | 0.80 / 12.2 |
| farneback_short, tau 0.1: E8 or flow | 0.94 (257/274) | 18.0 | 0.76 | 0.84 | 0.95 / 22.2 | 0.93 / 14.2 |
| farneback_short, tau 0.1: E8 and flow | 0.82 (226/274) | 1.3 | 0.97 | 0.89 | 0.84 / 1.7 | 0.82 / 1.0 |
| farneback_short, tau 0.2: flow | 0.81 (222/274) | 19.1 | 0.79 | 0.80 | 0.79 / 26.1 | 0.83 / 12.7 |
| farneback_short, tau 0.2: E8 or flow | 0.94 (258/274) | 19.6 | 0.75 | 0.83 | 0.96 / 25.5 | 0.93 / 14.2 |
| farneback_short, tau 0.2: E8 and flow | 0.84 (230/274) | 1.3 | 0.97 | 0.90 | 0.85 / 1.7 | 0.83 / 1.0 |
| raft, tau 0.05: flow | 0.86 (236/274) | 23.9 | 0.76 | 0.81 | 0.82 / 31.1 | 0.89 / 17.3 |
| raft, tau 0.05: E8 or flow | 0.94 (258/274) | 24.1 | 0.70 | 0.80 | 0.96 / 30.5 | 0.93 / 18.3 |
| raft, tau 0.05: E8 and flow | 0.86 (236/274) | 1.6 | 0.97 | 0.91 | 0.85 / 1.7 | 0.87 / 1.5 |
| raft, tau 0.1: flow | 0.86 (236/274) | 24.9 | 0.75 | 0.80 | 0.82 / 32.7 | 0.89 / 17.8 |
| raft, tau 0.1: E8 or flow | 0.94 (258/274) | 25.2 | 0.69 | 0.79 | 0.96 / 32.2 | 0.93 / 18.8 |
| raft, tau 0.1: E8 and flow | 0.86 (237/274) | 1.6 | 0.97 | 0.91 | 0.86 / 1.7 | 0.87 / 1.5 |
| raft, tau 0.2: flow | 0.87 (238/274) | 26.8 | 0.74 | 0.80 | 0.84 / 35.5 | 0.89 / 18.8 |
| raft, tau 0.2: E8 or flow | 0.95 (259/274) | 27.1 | 0.67 | 0.78 | 0.97 / 34.9 | 0.93 / 19.8 |
| raft, tau 0.2: E8 and flow | 0.86 (237/274) | 1.6 | 0.97 | 0.91 | 0.86 / 1.7 | 0.87 / 1.5 |

## On-track policy (alarm only on the tracks)

| Stop finder | Recall | False/h | Precision | F1 | 10th: recall / false/h | bicentennial: recall / false/h |
|---|---|---|---|---|---|---|
| box (E8) | 0.73 (85/117) | 3.4 | 0.84 | 0.78 | 0.76 / 4.4 | 0.69 / 2.5 |
| farneback, tau 0.05: flow | 0.60 (70/117) | 20.4 | 0.50 | 0.54 | 0.55 / 26.1 | 0.65 / 15.3 |
| farneback, tau 0.05: E8 or flow | 0.79 (93/117) | 19.4 | 0.50 | 0.61 | 0.80 / 26.1 | 0.79 / 13.2 |
| farneback, tau 0.05: E8 and flow | 0.56 (66/117) | 2.7 | 0.83 | 0.67 | 0.60 / 3.9 | 0.53 / 1.5 |
| farneback, tau 0.1: flow | 0.64 (75/117) | 22.8 | 0.49 | 0.56 | 0.62 / 28.8 | 0.66 / 17.3 |
| farneback, tau 0.1: E8 or flow | 0.79 (93/117) | 21.5 | 0.47 | 0.59 | 0.80 / 28.8 | 0.79 / 14.7 |
| farneback, tau 0.1: E8 and flow | 0.64 (75/117) | 2.9 | 0.83 | 0.72 | 0.67 / 3.9 | 0.61 / 2.0 |
| farneback, tau 0.2: flow | 0.68 (80/117) | 24.9 | 0.47 | 0.56 | 0.64 / 33.3 | 0.73 / 17.3 |
| farneback, tau 0.2: E8 or flow | 0.80 (94/117) | 23.6 | 0.45 | 0.58 | 0.82 / 32.7 | 0.79 / 15.3 |
| farneback, tau 0.2: E8 and flow | 0.68 (79/117) | 3.2 | 0.83 | 0.74 | 0.71 / 3.9 | 0.65 / 2.5 |
| farneback_short, tau 0.05: flow | 0.56 (65/117) | 19.6 | 0.49 | 0.52 | 0.47 / 23.3 | 0.63 / 16.3 |
| farneback_short, tau 0.05: E8 or flow | 0.77 (90/117) | 18.3 | 0.50 | 0.61 | 0.76 / 24.4 | 0.77 / 12.7 |
| farneback_short, tau 0.05: E8 and flow | 0.60 (70/117) | 2.7 | 0.83 | 0.70 | 0.60 / 3.9 | 0.60 / 1.5 |
| farneback_short, tau 0.1: flow | 0.62 (73/117) | 23.3 | 0.47 | 0.54 | 0.60 / 29.9 | 0.65 / 17.3 |
| farneback_short, tau 0.1: E8 or flow | 0.79 (92/117) | 21.8 | 0.47 | 0.59 | 0.80 / 29.9 | 0.77 / 14.2 |
| farneback_short, tau 0.1: E8 and flow | 0.62 (72/117) | 2.9 | 0.82 | 0.70 | 0.64 / 3.9 | 0.60 / 2.0 |
| farneback_short, tau 0.2: flow | 0.62 (73/117) | 25.2 | 0.45 | 0.53 | 0.60 / 33.8 | 0.65 / 17.3 |
| farneback_short, tau 0.2: E8 or flow | 0.79 (92/117) | 23.6 | 0.44 | 0.57 | 0.80 / 33.8 | 0.77 / 14.2 |
| farneback_short, tau 0.2: E8 and flow | 0.65 (76/117) | 3.2 | 0.82 | 0.73 | 0.67 / 3.9 | 0.63 / 2.5 |
| raft, tau 0.05: flow | 0.69 (81/117) | 29.7 | 0.45 | 0.55 | 0.64 / 38.3 | 0.74 / 21.9 |
| raft, tau 0.05: E8 or flow | 0.80 (94/117) | 27.6 | 0.42 | 0.55 | 0.80 / 37.7 | 0.81 / 18.3 |
| raft, tau 0.05: E8 and flow | 0.67 (78/117) | 3.2 | 0.82 | 0.74 | 0.67 / 3.9 | 0.66 / 2.5 |
| raft, tau 0.1: flow | 0.69 (81/117) | 29.7 | 0.45 | 0.54 | 0.64 / 38.8 | 0.74 / 21.4 |
| raft, tau 0.1: E8 or flow | 0.80 (94/117) | 27.6 | 0.42 | 0.55 | 0.80 / 38.3 | 0.81 / 17.8 |
| raft, tau 0.1: E8 and flow | 0.68 (80/117) | 3.2 | 0.83 | 0.75 | 0.71 / 3.9 | 0.66 / 2.5 |
| raft, tau 0.2: flow | 0.71 (83/117) | 31.8 | 0.43 | 0.53 | 0.67 / 42.7 | 0.74 / 21.9 |
| raft, tau 0.2: E8 or flow | 0.82 (96/117) | 29.7 | 0.40 | 0.54 | 0.84 / 42.2 | 0.81 / 18.3 |
| raft, tau 0.2: E8 and flow | 0.69 (81/117) | 3.2 | 0.83 | 0.76 | 0.71 / 3.9 | 0.68 / 2.5 |

## What it shows

- **Flow does not beat E8's box-overlap check for "standing still".** Best per role (merged policy; E8: 0.90 at 2.1/h):
  - flow alone (tracker + flow stillness): RAFT 0.86 at 24/h, Farneback 0.77-0.85 at 14-21/h;
  - E8 or flow: 0.94-0.95, but 15-27 false alarms/h;
  - E8 and flow (E8 stops kept only if the flow says still): 0.86 at 1.6/h (RAFT), 0.79-0.85 at 1.1-1.3/h (Farneback).
- **Farneback is unreliable here**: on large, smooth car bodies near the camera it reports almost no motion even when
  the car moves ~50 px between frames (checked on bicentennial_DSCF0009 at 456 s; the call itself recovers a known
  shift exactly). Measuring over 0.04 s instead of 0.2 s did not help. Moving cars look still, so the tracker stitches
  'stops' out of passing traffic; in the sampled false alarms the box sits over empty road.
- **RAFT measures motion better** (inside E8 stops: still on 74-78% of frames, median 0.008 box-heights/s, vs 52-73%
  for Farneback), but the stop finder built on it still produces ~24 false alarms/h.
- Run cost: RAFT-large on a Colab L4, ~3 min per recording (one VM was lost and the run resumed); Farneback ~74 s per
  recording on the Mac.
