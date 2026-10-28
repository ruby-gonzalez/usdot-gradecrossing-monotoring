# E44: a re-identifying tracker (BoT-SORT + ReID) for the stop rule, 23 recordings, 3.77 h

| Variant | Merged recall | False/h | Precision | On-track recall | On-track false/h | E42 false alarms left (all 14 / 4 stitched) |
|---|---|---|---|---|---|---|
| pipeline v2, its own detections (no tracker) | 0.93 (256/274) | 4.8 | 0.91 | 0.71 (83/117) | 3.7 | 14/14 · 4/4 |
| tracked boxes, ID-free (reference) | 0.92 (252/274) | 4.8 | 0.90 | 0.70 (82/117) | 3.7 | 11/14 · 2/4 |
| tracked boxes, one ID holds >= 50% of the stop | 0.91 (249/274) | 3.7 | 0.92 | 0.68 (80/117) | 2.9 | 10/14 · 1/4 |
| tracked boxes, one ID holds >= 60% of the stop | 0.89 (243/274) | 3.7 | 0.92 | 0.68 (79/117) | 2.7 | 10/14 · 1/4 |
| tracked boxes, one ID holds >= 70% of the stop | 0.88 (240/274) | 3.7 | 0.92 | 0.65 (76/117) | 2.7 | 10/14 · 1/4 |
| tracked boxes, one ID holds >= 80% of the stop | 0.84 (231/274) | 3.7 | 0.92 | 0.64 (75/117) | 2.7 | 10/14 · 1/4 |
| stops inside one track ID | 0.90 (246/274) | 4.2 | 0.92 | 0.68 (80/117) | 2.9 | 10/14 · 1/4 |

Tracking time on the Mac (MPS): median 147 s per 10-minute recording.

## What it shows

- **The tracker's boxes alone already change things:** the same rule on BoT-SORT's boxes (IDs ignored) catches 4 events
  fewer (252 vs 256; the tracker drops boxes it has not confirmed) at the same 4.8 false alarms/h, and 3 of the 14 E42
  false alarms disappear (2 of the 4 stitched ones), because a stream of cars gives fewer confirmed boxes.
- **Requiring one vehicle ID per stop works as intended but costs real events.** With 'one ID holds >= 50 % of the
  stop' false alarms drop 4.8 -> 3.7/h (on the tracks 3.7 -> 2.9/h) and only 1 of the 4 stitched false alarms is left,
  but recall drops 0.93 -> 0.91 (256 -> 249); stricter shares lose more (0.84 at 80 %). Stops formed inside one ID:
  0.90 at 4.2/h. Real stops lose their ID too: a waiting car is occluded by passing traffic, or re-acquired under a new ID.
- **Not adopted as a filter** (recall first). Candidate use: as a priority signal, e.g. a stop with no dominant ID is
  shown as NORMAL even when V-JEPA agrees; or a tracker tuned for parked vehicles (longer track buffer, appearance
  threshold) so IDs survive occlusion.
- Cost: about 2.5 min per 10-minute recording on the Mac (MPS), YOLO11m 960 px at 5 fps, ReID from the detector's own features.
