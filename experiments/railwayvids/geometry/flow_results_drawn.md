# E38: optical-flow stillness instead of / next to E8's box-overlap check

Flow methods scored: farneback, farneback_short, raft. Same YOLO11n detections (5 fps), same footprint rule and scoring as E8 (v4 labels, 3.8 h).

- farneback: inside E8 stops, the box flow (75th percentile) is below 0.05 / 0.1 / 0.2 box-heights per second on 58% / 65% / 73% of the frames
- farneback_short: inside E8 stops, the box flow (75th percentile) is below 0.05 / 0.1 / 0.2 box-heights per second on 52% / 60% / 67% of the frames
- raft: inside E8 stops, the box flow (75th percentile) is below 0.05 / 0.1 / 0.2 box-heights per second on 74% / 76% / 78% of the frames

## Merged policy (on the tracks or too close)

| Stop finder | Recall | False/h | Precision | F1 | 10th: recall / false/h | bicentennial: recall / false/h |
|---|---|---|---|---|---|---|
| box (E8) | 0.91 (248/274) | 3.2 | 0.94 | 0.92 | 0.91 / 2.8 | 0.90 / 3.6 |
| farneback, tau 0.05: flow | 0.77 (211/274) | 17.2 | 0.79 | 0.78 | 0.73 / 23.3 | 0.80 / 11.7 |
| farneback, tau 0.05: E8 or flow | 0.94 (258/274) | 17.8 | 0.76 | 0.84 | 0.94 / 23.3 | 0.94 / 12.7 |
| farneback, tau 0.05: E8 and flow | 0.81 (223/274) | 1.9 | 0.96 | 0.88 | 0.79 / 2.2 | 0.83 / 1.5 |
| farneback, tau 0.1: flow | 0.81 (222/274) | 19.4 | 0.78 | 0.79 | 0.78 / 26.6 | 0.83 / 12.7 |
| farneback, tau 0.1: E8 or flow | 0.95 (260/274) | 19.1 | 0.75 | 0.84 | 0.95 / 25.5 | 0.95 / 13.2 |
| farneback, tau 0.1: E8 and flow | 0.85 (232/274) | 2.1 | 0.95 | 0.90 | 0.85 / 2.2 | 0.84 / 2.0 |
| farneback, tau 0.2: flow | 0.84 (231/274) | 21.5 | 0.77 | 0.80 | 0.79 / 29.9 | 0.88 / 13.7 |
| farneback, tau 0.2: E8 or flow | 0.95 (260/274) | 20.7 | 0.73 | 0.82 | 0.95 / 28.3 | 0.95 / 13.7 |
| farneback, tau 0.2: E8 and flow | 0.86 (237/274) | 2.7 | 0.95 | 0.90 | 0.85 / 2.8 | 0.87 / 2.5 |
| farneback_short, tau 0.05: flow | 0.75 (206/274) | 14.9 | 0.82 | 0.78 | 0.69 / 19.4 | 0.80 / 10.7 |
| farneback_short, tau 0.05: E8 or flow | 0.95 (259/274) | 15.6 | 0.79 | 0.86 | 0.95 / 19.4 | 0.94 / 12.2 |
| farneback_short, tau 0.05: E8 and flow | 0.80 (218/274) | 1.9 | 0.96 | 0.87 | 0.74 / 2.2 | 0.84 / 1.5 |
| farneback_short, tau 0.1: flow | 0.80 (220/274) | 18.0 | 0.79 | 0.80 | 0.78 / 24.4 | 0.82 / 12.2 |
| farneback_short, tau 0.1: E8 or flow | 0.95 (260/274) | 18.3 | 0.76 | 0.84 | 0.95 / 23.8 | 0.95 / 13.2 |
| farneback_short, tau 0.1: E8 and flow | 0.84 (230/274) | 2.1 | 0.95 | 0.89 | 0.84 / 2.2 | 0.84 / 2.0 |
| farneback_short, tau 0.2: flow | 0.81 (222/274) | 20.4 | 0.77 | 0.79 | 0.79 / 28.3 | 0.83 / 13.2 |
| farneback_short, tau 0.2: E8 or flow | 0.95 (261/274) | 20.2 | 0.74 | 0.83 | 0.96 / 27.2 | 0.95 / 13.7 |
| farneback_short, tau 0.2: E8 and flow | 0.85 (234/274) | 2.1 | 0.96 | 0.90 | 0.85 / 2.2 | 0.86 / 2.0 |
| raft, tau 0.05: flow | 0.85 (234/274) | 24.9 | 0.75 | 0.80 | 0.81 / 34.4 | 0.89 / 16.3 |
| raft, tau 0.05: E8 or flow | 0.95 (260/274) | 23.9 | 0.70 | 0.81 | 0.95 / 33.3 | 0.95 / 15.3 |
| raft, tau 0.05: E8 and flow | 0.87 (239/274) | 2.4 | 0.95 | 0.91 | 0.84 / 2.2 | 0.90 / 2.5 |
| raft, tau 0.1: flow | 0.85 (234/274) | 25.7 | 0.74 | 0.79 | 0.81 / 35.5 | 0.89 / 16.8 |
| raft, tau 0.1: E8 or flow | 0.95 (260/274) | 24.7 | 0.69 | 0.80 | 0.95 / 34.4 | 0.95 / 15.8 |
| raft, tau 0.1: E8 and flow | 0.88 (240/274) | 2.4 | 0.95 | 0.91 | 0.85 / 2.2 | 0.90 / 2.5 |
| raft, tau 0.2: flow | 0.86 (237/274) | 27.9 | 0.72 | 0.79 | 0.83 / 38.3 | 0.89 / 18.3 |
| raft, tau 0.2: E8 or flow | 0.95 (261/274) | 26.5 | 0.68 | 0.79 | 0.96 / 37.2 | 0.95 / 16.8 |
| raft, tau 0.2: E8 and flow | 0.88 (241/274) | 2.4 | 0.95 | 0.91 | 0.85 / 2.2 | 0.90 / 2.5 |

## On-track policy (alarm only on the tracks)

| Stop finder | Recall | False/h | Precision | F1 | 10th: recall / false/h | bicentennial: recall / false/h |
|---|---|---|---|---|---|---|
| box (E8) | 0.72 (84/117) | 2.7 | 0.88 | 0.79 | 0.78 / 3.3 | 0.66 / 2.0 |
| farneback, tau 0.05: flow | 0.57 (67/117) | 18.8 | 0.51 | 0.54 | 0.55 / 23.8 | 0.60 / 14.2 |
| farneback, tau 0.05: E8 or flow | 0.79 (92/117) | 19.1 | 0.52 | 0.63 | 0.82 / 24.4 | 0.76 / 14.2 |
| farneback, tau 0.05: E8 and flow | 0.54 (63/117) | 1.9 | 0.88 | 0.67 | 0.62 / 2.8 | 0.47 / 1.0 |
| farneback, tau 0.1: flow | 0.62 (72/117) | 21.2 | 0.50 | 0.55 | 0.62 / 26.6 | 0.61 / 16.3 |
| farneback, tau 0.1: E8 or flow | 0.79 (93/117) | 21.2 | 0.51 | 0.62 | 0.82 / 27.2 | 0.77 / 15.8 |
| farneback, tau 0.1: E8 and flow | 0.62 (73/117) | 2.1 | 0.88 | 0.73 | 0.69 / 2.8 | 0.56 / 1.5 |
| farneback, tau 0.2: flow | 0.66 (77/117) | 24.1 | 0.47 | 0.55 | 0.64 / 31.1 | 0.68 / 17.8 |
| farneback, tau 0.2: E8 or flow | 0.79 (93/117) | 23.6 | 0.48 | 0.60 | 0.82 / 31.1 | 0.77 / 16.8 |
| farneback, tau 0.2: E8 and flow | 0.66 (77/117) | 2.4 | 0.87 | 0.75 | 0.73 / 2.8 | 0.60 / 2.0 |
| farneback_short, tau 0.05: flow | 0.52 (61/117) | 17.5 | 0.50 | 0.51 | 0.47 / 21.6 | 0.56 / 13.7 |
| farneback_short, tau 0.05: E8 or flow | 0.76 (89/117) | 18.0 | 0.52 | 0.62 | 0.78 / 22.7 | 0.74 / 13.7 |
| farneback_short, tau 0.05: E8 and flow | 0.57 (67/117) | 1.9 | 0.88 | 0.69 | 0.60 / 2.8 | 0.55 / 1.0 |
| farneback_short, tau 0.1: flow | 0.59 (69/117) | 21.2 | 0.49 | 0.53 | 0.60 / 26.6 | 0.58 / 16.3 |
| farneback_short, tau 0.1: E8 or flow | 0.78 (91/117) | 21.8 | 0.49 | 0.60 | 0.82 / 27.7 | 0.74 / 16.3 |
| farneback_short, tau 0.1: E8 and flow | 0.60 (70/117) | 2.1 | 0.87 | 0.71 | 0.65 / 2.8 | 0.55 / 1.5 |
| farneback_short, tau 0.2: flow | 0.59 (69/117) | 23.1 | 0.47 | 0.52 | 0.60 / 30.5 | 0.58 / 16.3 |
| farneback_short, tau 0.2: E8 or flow | 0.78 (91/117) | 23.3 | 0.47 | 0.58 | 0.82 / 31.1 | 0.74 / 16.3 |
| farneback_short, tau 0.2: E8 and flow | 0.64 (75/117) | 2.4 | 0.87 | 0.74 | 0.69 / 2.8 | 0.60 / 2.0 |
| raft, tau 0.05: flow | 0.68 (79/117) | 29.2 | 0.45 | 0.54 | 0.64 / 36.1 | 0.71 / 22.9 |
| raft, tau 0.05: E8 or flow | 0.79 (93/117) | 28.6 | 0.44 | 0.56 | 0.82 / 36.1 | 0.77 / 21.9 |
| raft, tau 0.05: E8 and flow | 0.66 (77/117) | 2.4 | 0.87 | 0.75 | 0.69 / 2.8 | 0.63 / 2.0 |
| raft, tau 0.1: flow | 0.68 (79/117) | 28.9 | 0.45 | 0.54 | 0.64 / 36.1 | 0.71 / 22.4 |
| raft, tau 0.1: E8 or flow | 0.79 (93/117) | 28.4 | 0.44 | 0.56 | 0.82 / 36.1 | 0.77 / 21.4 |
| raft, tau 0.1: E8 and flow | 0.68 (79/117) | 2.4 | 0.87 | 0.76 | 0.73 / 2.8 | 0.63 / 2.0 |
| raft, tau 0.2: flow | 0.69 (81/117) | 30.8 | 0.43 | 0.53 | 0.67 / 39.4 | 0.71 / 22.9 |
| raft, tau 0.2: E8 or flow | 0.80 (94/117) | 30.2 | 0.42 | 0.55 | 0.84 / 39.4 | 0.77 / 21.9 |
| raft, tau 0.2: E8 and flow | 0.68 (80/117) | 2.4 | 0.88 | 0.77 | 0.73 / 2.8 | 0.65 / 2.0 |

