# E40: optical flow as a filter for the CHECK queue

CHECK items: kNN k=50 / 0.6, no YOLO + geometry alarm (hand-drawn zones, E39) within 1 s. 274 alarm-worthy clips; YOLO + geometry catches 248 (0.91).

| Queue | Items / h | Labelled items that are real | Real events added beyond YOLO | Recall with the queue |
|---|---|---|---|---|
| kNN queue, no flow | 5.3 | 62% (10/16) | +7 | 0.93 |
| kNN queue + raft filter (drop if everything in the area keeps moving) | 4.2 | 67% (8/12) | +6 | 0.93 |
| (events lost by the raft filter: 1) | | | | |
| kNN queue + farneback filter (drop if everything in the area keeps moving) | 4.0 | 67% (8/12) | +6 | 0.93 |
| (events lost by the farneback filter: 1) | | | | |

- raft: kept: still vehicle 12, kept: no vehicle box 4, dropped 4
- farneback: kept: still vehicle 11, dropped 5, kept: no vehicle box 4
