# E42: why the best pipeline raises false alarms and misses events

Pipeline: E41 (YOLO11m, hand-drawn zones, E39 rule), all 23 recordings, v4 labels. Cases: 14 false alarms, 25 alarms at
unlabelled moments, 23 missed alarm-worthy clips. Each case was diagnosed automatically (`error_analysis.py`,
`data/best_pipeline/errors/cases.json`) and checked by eye on a drawn frame (`data/best_pipeline/errors/*.jpg`).
Candidate fixes were tested on the same detections (`fixes.py`, `fixes_results.md`).

## 1. False alarms (14)

| Cause (checked by eye) | Cases | Where | Level |
|---|---|---|---|
| **Car cut off at the bottom-left / left edge of the picture, inside the near too-close area** | 7 | bicentennial 0015 x2, 0053, 0064, 0350 x2, 0384 | 4 HIGH, 3 NORMAL |
| **A 'stop' stitched from different vehicles passing the same spot** (stream of cars, a long truck crossing slowly) | 4 | 10th 0315, 0320, 0373, 0390 | all NORMAL |
| Car waiting at the edge of the far too-close area, two queued cars merged, label says moving | 3 | 10th 0302, 0304, 0375 | 1 HIGH, 2 NORMAL |

- **The 'one large object'** (e.g. 10th_DSCF0315 at 3:19): YOLO boxes the cars separately; the stop grouping does not know
  which car a box belongs to (it only asks whether a new box overlaps the first one by >= 50%), so a dense stream of cars
  through one spot continues one 'stop' for 3 s and its median box blends several cars. These alarms last 0-0.2 s
  after the 3-s mark and are all NORMAL (V-JEPA does not agree).
- **Bicentennial corner:** the near too-close area is drawn down to the bottom-left corner of the picture. Cars waiting
  there are cut off by the image edge, so their box bottom (the 'footprint') is the image edge, inside the area. Some
  alarms last 40-60 s: cars really are standing there; whether that is 'too close' depends on where the stop line is
  relative to the drawn area. The labelled clip at those times is about other, moving cars.

## 2. Alarms at unlabelled moments (25)

- **About 16 look like real events nobody labelled**: a white pickup standing on the tracks (10th_DSCF0390 6:48), a red
  pickup on the far rail (10th_DSCF0344), queues of cars stopped across the rails at night (bicentennial 0064, 0066,
  0069), pickups standing on the tracks in heavy traffic (bicentennial 0385 2:22, 2:38, 3:05).
- **About 9 are the bicentennial corner / edge pattern** above (cut-off cars at the left or bottom edge): unclear.
- The labelled clips are moments picked by reviewers, not a complete record: 'unlabelled' alarms are often correct.

## 3. Missed events (23)

| Stage that failed (automatic, checked by eye) | Cases | What happens |
|---|---|---|
| **Stop found, alarm after the clip ends** ('too late') | 5 | the vehicle does stop (4.8-66 s), but the clip is 4-14 s long and ends before the 3-s timer fires; the alarm comes 1-3 s after the clip |
| **Slow / creeping vehicle on the tracks, never 3 s still** | 4 | labels 'on_track_slow_long' / 'driving slowly'; the rule needs standing still |
| **Short stop or flickering box (1-2.4 s)** | 5 | near-camera cut-off cars at night, a car creeping on the far rail |
| **Footprint just below the too-close threshold** (3-9% in the far too-close area at the 10th) | 4 | cars waiting just past the far stop line; 3 of these clips are noted 'On another road' |
| Storm | 2 | 10th_DSCF0348: boxes flicker and jump, no stable stop (not camera shake: the frame moves <= 5 px there, E45) |
| Night glare / no box at the start of a recording | 2 | bicentennial 0066, 0017 (clip at 0-5 s) |
| Other (too-late in a 7-s clip with a stop starting 6.6 s in) | 1 | 10th_DSCF0315 9:41 |

4 of the 23 are caught by the CHECK queue.

## 4. Fixes tested (same detections, v4 labels; baseline 0.92 recall at 3.7 false alarms/h)

| Fix | Merged recall · false/h | On-track recall · false/h | Verdict |
|---|---|---|---|
| Baseline (E41) | 0.92 · 3.7 | 0.68 · 2.7 | |
| Score alarms up to 3 s after the clip end (a 3-s rule cannot fire earlier) | 0.94 · 3.7 | | +6 events: a scoring/labelling artefact, not a detection miss |
| Dwell rule: a vehicle on the rails >= 5 s, moving or not, raises ON | 0.92 · 4.0 | **0.71 · 3.7** | +4 on-track events (slow / creeping vehicles) |
| Too-close threshold 5% instead of 10% | 0.93 · 4.5 | 0.68 · 2.7 | +4 events (far-side cars), +0.8/h |
| Stop must last 4 s | 0.88 · 2.1 | 0.64 · 0.8 | loses 10 real events: rejected |
| Stop time 2.5 s | 0.92 · 4.5 | 0.68 · 3.2 | no gain: rejected |
| Strict stillness (box centre travels <= 0.5 box-heights, consecutive IoU >= 0.5) | 0.41 · 1.3 | 0.15 · 0.3 | real stops move too (queues creep): rejected |
| Gentler stillness (travel <= 0.6-1.5 box-heights in the first 3 s; box-width spread) | 0.85-0.92 · 2.4-3.7 | | every setting that removes false alarms removes real stops: rejected |
| No CLOSE for boxes cut off by the image edge | 0.54 · 1.6 | | most real too-close events at bicentennial are cut-off cars: rejected |

## 4b. Mitigations tested (`mitigations.py`, `mitigations_results.md`)

| Mitigation | Merged recall · false/h | On-track recall · false/h |
|---|---|---|
| Baseline (E41) | 0.92 (251) · 3.7 | 0.68 · 2.7 |
| G: a stop continues only with a box that looks like the same vehicle (colour histogram), threshold 0.6 | 0.91 · 3.4 | 0.68 · 2.1 |
| C: dwell on the rails >= 5 s | 0.92 · 4.0 | 0.71 · 3.7 |
| D: 5% for the too-close areas beyond the tracks | 0.93 · 4.5 | 0.68 · 2.7 |
| H: cut-off boxes judged by distance to the rail zone | 0.87 · 1.6 | 0.68 · 2.7 |
| **C + D (recommended)** | **0.93 (256) · 4.8** | **0.71 · 3.7** |
| C + D + H | 0.88 · 2.1 | 0.71 · 3.7 |

## 5. Flaws in the design, and what to do

**Labels (the largest share).**
- Clips are short snippets (often 4-5 s) around the moment of stopping. A rule that waits 3 s can only fire near or after
  the end of such a clip, so 5-6 'misses' are detections that arrive just after it.
  - Fix: label the whole stop (until the vehicle leaves), or score with a 3-s grace after the clip end.
- The clips are not exhaustive: about 16 of 25 'unlabelled' alarms look real.
  - Fix: review the 25 unlabelled alarms and the 14 false alarms on a labelling page and build dataset v5.
  - Fix: label one or two recordings completely (every stop), so recall and false alarms can be measured honestly.
- Disputed clips ('On another road', 3 of the 23 misses) still count.
  - Fix: settle them (the page for the ~22 such clips is still to be built).

**Zone definitions.**
- Bicentennial: the near too-close area reaches the bottom-left image corner, where waiting cars are cut off by the
  picture. 7 false alarms and ~9 unclear alarms come from there. Ignoring cut-off boxes is not an option (recall 0.54).
  - Fix: redraw that area to end at the near stop line.
  - Fix: write down, per crossing, where a waiting car stops being safe; at the 10th the far side is a queue for the
    next intersection.
- 10th, far side: cars waiting just past the far stop line overlap the thin far too-close strip by 3-9% and are missed,
  while similar cars at 10-16% raise alarms.
  - Fix: widen the far-side strips by about a car length, or use a 5% threshold there (+4 events, +0.8/h).

**Stop logic.**
- The 'stopped' test does not know which vehicle a box belongs to, so a stream of different cars or a long truck can
  form a 3-s 'stop'. Box geometry alone cannot separate this from real stops (all stillness filters cost real events).
  - Fix: a tracker that follows each vehicle by appearance (e.g. ByteTrack / BoT-SORT with re-identification), so a
    stop belongs to one vehicle (next experiment).
  - Meanwhile: these alarms are already NORMAL (V-JEPA disagrees): show NORMAL alarms with lower priority.
- Slow or creeping vehicles on the tracks never stand still for 3 s, but the labels count them.
  - Fix: add the dwell-on-rails rule (+4 on-track events for +1 false alarm/h on the tracks).
- In the storm the box grouping breaks.
  - Tested (E45, `stabilise.py`): registering the frames to the empty view does not help; the camera moves <= 5 px there.
    The boxes flicker in the rain; a tracker that bridges missing boxes is the better candidate (E44).

**What is not the problem.** YOLO itself: only 2 of 23 misses have no box (glare, a clip at 0-5 s). The pretrained
detector finds the vehicles; the errors come from labels, zones and the stop / footprint rules.
