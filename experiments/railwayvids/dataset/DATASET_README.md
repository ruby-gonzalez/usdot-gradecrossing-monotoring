# Railway crossing stops — v2

Short video segments from two urban rail grade crossings in which vehicles **stop on, or near, the
tracks**, together with hard negatives (moving traffic, vehicles waiting at the stop line). Each
segment is labelled by a human reviewer. Intended for training and evaluating "vehicle stopped on
the crossing" detectors, and for stress tests (severe weather, camera shake, night).

**v2** adds {{N_YOLO}} segments found by a second, independent scanner (YOLO), labelled by the same
reviewer, to the v1 segments. Everything in v1 is unchanged.

## Start here

| To… | Open |
|---|---|
| Watch examples of each class | `clips/<class>/*.mp4`: one folder per label |
| Skim many segments quickly | `thumbnails/*.jpg`: 6 frames per segment |
| See every label, time, tag and note | `annotations/segments.csv` (opens in Excel / Google Sheets) |
| Find the full source video for a segment | `recording_file` column → the raw recordings on the project Drive; `event_start_s` / `event_end_s` are seconds into that video |
| Draw the danger zone or an "empty" view of a camera | `zones/<recording>.json`, `references/<recording>.png` |

Load and filter in Python:

```python
import pandas as pd
seg = pd.read_csv("annotations/segments.csv")
on_track  = seg[seg.label == "stop"]                         # vehicle stopped on the tracks > 3 s
alarm     = seg[seg.flag_recommended]                        # on the tracks OR stopped too close
stress    = seg[seg.tags.str.contains("severe_weather|camera_shake", na=False)]
night     = seg[seg.lighting == "night"]
# split by recording so the same scene never appears in both train and test
test_recs = ["10th_DSCF0348", "bicentennial_DSCF0066"]
train, test = seg[~seg.recording.isin(test_recs)], seg[seg.recording.isin(test_recs)]
print(on_track[["segment_id", "clip_file", "reviewer_note"]].head())
```

Paths in `clip_file` are relative to this folder.

## Contents

| | Count |
|---|---|
| Sites | 2 (`10th`, `bicentennial`), fixed elevated cameras, 1280×720, 25/30 fps |
| Source recordings | 23 unedited recordings, ~10 min each (3.8 h): 14 day, 3 dusk, 6 night (IR). Not included; see `annotations/recordings.csv` |
| Segments | **{{N_SEGMENTS}}**: {{N_VJEPA}} found by the V-JEPA scan, {{N_YOLO}} found by the YOLO scan, {{N_ORIG}} original hand-picked clips (`found_by` column) |

| Label | Folder | Reviewed scan segments | Original clips |
|---|---|---|---|
{{LABEL_ROWS}}

**Sub-labels** (`sublabel`): {{SUBLABELS}}.

| Sub-label | Meaning |
|---|---|
| `on_track_full` | the whole vehicle is stopped on the tracks |
| `on_track_partial` | the front or rear part of the vehicle fouls the track |
| `on_track_slow_long` | crawling over the tracks or stopping ~2–3 s; the reviewer wants it flagged |
| `near_foul_zone` | stopped **past the stop line**, too close to the rails; the reviewer suggests flagging |
| `near_exit_side` | stopped just after the tracks |
| `near_behind_stop_line` | waiting behind the stop line, where it should (safe) |
| `near_unspecified` | near, no note: on-track, too close or safe can't be told; exclude it or label it |
| `moving_normal` / `moving_slow_or_brief_stop` / `moving_cross_road` | normal traffic / slow or a brief stop / a stop on the parallel road, not the crossing road |

Sub-labels for reviewed segments are **derived automatically from the reviewer's notes**
(`sublabel_source = derived_from_note`); check them before relying on them. `flag_recommended =
true` for on-track stops and stops too close to the rails.

**Tags** (`tags`, `;`-separated): {{TAGS}}.
- **Lighting** comes from the recording.
- **The rest come from the notes:** `severe_weather` (rain, wind; recording `10th_DSCF0348`), `camera_shake`, `debris` (boxes, cones and palm leaves blown across the tracks), `occlusion`, `partial_visibility`, `large_vehicle`, `turning`, `stop_ends_in_segment`, `reviewer_says_flag`.
- **Stress-test subset:** `severe_weather` or `camera_shake`.

## Files

```
annotations/segments.csv / .json   one row per segment (columns below)
annotations/recordings.csv         recording id, site, file name in the source folder, lighting, fps, duration, camera setup
clips/<label>/<segment_id>.mp4     H.264, no audio; scan segments padded by 2 s on each side
thumbnails/<segment_id>.jpg        6 frames across the event (scan segments show the danger zone in yellow)
zones/<recording>.json             danger-zone polygon used by the scanners (1280×720 px)
references/<recording>.png         median background of each recording ("empty" view of that camera)
```

`segments.csv` columns:
- **Identity and files:** `segment_id`, `clip_file`, `thumbnail`.
- **Origin:** `source` (`vjepa_scan_review` | `yolo_scan_review` | `original_clip`), `found_by`.
- **Where it comes from:** `site`, `recording`, `recording_file`, `lighting`.
- **Times in the source recording, in seconds:** `event_start_s`, `event_end_s`, and the padded clip extent `clip_start_s`, `clip_end_s`.
- **Labels:** `label`, `sublabel`, `sublabel_source`, `flag_recommended`, `tags`, `reviewer_note`.
- **Scanner evidence:** `vjepa_persist_score` (V-JEPA scan segments) and `yolo_stationary_s` (how long YOLO saw the vehicle stand still, for YOLO scan segments).

## How the segments were made

1. **Original clips:** 46 clips (30 "on tracks", 16 "normal") labelled by hand and located in their
   source recordings. Four duplicated "normal" files were removed.
2. **V-JEPA scan:** all 23 recordings were scanned with frozen V-JEPA 2 features (ViT-L, one 2 s
   window per second). A candidate was emitted where some patch of the danger zone stayed different
   from that camera's median for ≥ 3 s. The reviewer labelled the candidates that didn't overlap the
   original clips.
3. **YOLO scan:** YOLO11n (COCO) ran on all 23 recordings at 5 fps. An alarm was emitted where a vehicle
   box stayed in place for ≥ 3 s with its footprint on, or within 0.75 box-heights of, the rail band.
   The reviewer labelled the alarms that fell outside everything already labelled.

The two scanners are independent, so their union covers more events than either. Each found real
stops the other missed.

## Caveats

- **Not exhaustive.** Only stretches flagged by one of the scanners, or hand-picked, are labelled.
  Unlisted time is not confirmed to be empty.
- **Candidate bias.** Negatives are hard negatives that a scanner flagged, not a random sample of
  normal traffic.
- **Mirrored video.** The camera overlay text reads mirrored (frames are horizontally flipped),
  consistently.
- **Hand-drawn danger zones**, transferred between recordings of the same camera setup. In some
  framings (e.g. `10th_DSCF0348`) the zone's far end stops short of where vehicles stop.
- **Privacy.** Public roads; vehicles and licence plates are visible. Share within the project
  only, and blur before any public release.
- **Splits.** Segments from the same recording are correlated. Split by recording, or hold out a
  whole site.
