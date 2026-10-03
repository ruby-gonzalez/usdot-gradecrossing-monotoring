# Railway crossing stops — v1

Short video segments from two urban rail grade crossings in which vehicles **stop on, or near, the
tracks**, together with hard negatives (moving traffic, vehicles waiting at the stop line). Each
segment is labelled by a human reviewer. Intended for training and evaluating "vehicle stopped on
the crossing" detectors, and for stress tests (severe weather, camera shake, night).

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
stress    = seg[seg.tags.str.contains("severe_weather|camera_shake")]
night     = seg[seg.lighting == "night"]
# split by recording so the same scene never appears in both train and test
test_recs = ["10th_DSCF0348", "bicentennial_DSCF0066"]
train, test = seg[~seg.recording.isin(test_recs)], seg[seg.recording.isin(test_recs)]
print(on_track[["segment_id", "clip_file", "reviewer_note"]].head())
```

A clip path in `clip_file` is relative to this folder. Segments marked `source = original_clip` are
the original hand-labelled clips; `candidate_review` segments were found by the V-JEPA scan and
labelled by a reviewer (see "How the segments were made" below).

## Contents

| | Count |
|---|---|
| Sites | 2 (`10th`, `bicentennial`), fixed elevated cameras, 1280×720, 25/30 fps |
| Source recordings | 23 unedited recordings, ~10 min each (3.8 h): 14 day, 3 dusk, 6 night (IR). Not included; see `annotations/recordings.csv` |
| Segments | **281** (235 reviewed candidates + 46 original labelled clips) |

| Label | Folder | Reviewed candidates | Original clips |
|---|---|---|---|
| `stop`: a vehicle makes a complete stop **on the tracks** (any part of it over a rail) for > 3 s | `clips/on_track_stop/`, `clips/original_on_track_stop/` | 57 | 30 |
| `near`: a vehicle stops **near but not on** the tracks | `clips/near_track_stop/` | 85 | — |
| `moving`: moving traffic, no stop (or a stop on the cross road) | `clips/moving_or_no_stop/`, `clips/original_normal/` | 87 | 16 |
| `unsure` | `clips/unsure/` | 6 | — |

### Sub-labels

Sub-labels are **derived automatically from the reviewer's notes** (`sublabel_source =
derived_from_note`). Check them before relying on them.

| Sub-label | Meaning | n |
|---|---|---|
| `on_track_full` | the whole vehicle is stopped on the tracks | 39 (+30 original) |
| `on_track_partial` | the front or rear part of the vehicle fouls the track | 15 |
| `on_track_slow_long` | crawling over the tracks or stopping ~2–3 s; the reviewer wants it flagged | 3 |
| `near_foul_zone` | stopped **past the stop line**, too close to the rails; the reviewer suggests flagging | 50 |
| `near_exit_side` | stopped just after the tracks | 2 |
| `near_behind_stop_line` | waiting behind the stop line, where it should (safe) | 7 |
| `near_unspecified` | near, no note | 26 |
| `moving_normal` / `moving_slow_or_brief_stop` / `moving_cross_road` | normal traffic / slow or a brief stop / a stop on the parallel road, not the crossing road | 78 / 7 / 2 |

`flag_recommended = true` for on-track stops and foul-zone or exit-side stops. This is the reviewer's
view that a vehicle stopped too close to the rails deserves at least a warning.

### Tags (`tags` column, `;`-separated)

- **Lighting** (from the recording): `day`, `dusk`, `night`.
- **From the notes:**
  - `severe_weather` (rain, wind; recording `10th_DSCF0348`), `camera_shake`, `debris` (boxes, cones and palm leaves blown across the tracks), `occlusion` (e.g. a bus);
  - `partial_visibility` (vehicle at the frame edge), `large_vehicle`, `turning`, `stop_ends_in_segment`, `reviewer_says_flag`.

**Stress-test subset:** filter on `severe_weather` or `camera_shake`.

## Files

```
annotations/segments.csv / .json   one row per segment (columns below)
annotations/recordings.csv         recording id, site, file name in the source folder, lighting, fps, duration, camera setup
clips/<label>/<segment_id>.mp4     H.264, no audio; reviewed segments padded by 2 s on each side
thumbnails/<segment_id>.jpg        6 frames across the event (reviewed segments show the danger zone in yellow)
zones/<recording>.json             danger-zone polygon used when flagging candidates (1280×720 px)
references/<recording>.png         median background of each recording ("empty" view of that camera)
```

`segments.csv` columns:
- **Identity and files:** `segment_id`, `clip_file`, `thumbnail`, `source` (`candidate_review` | `original_clip`).
- **Where it comes from:** `site`, `recording`, `recording_file`, `lighting`.
- **Times in the source recording, in seconds:** `event_start_s`, `event_end_s`, and the padded clip extent `clip_start_s`, `clip_end_s`.
- **Labels:** `label`, `sublabel`, `sublabel_source`, `flag_recommended`, `tags`, `reviewer_note`.
- **Score:** `vjepa_persist_score`, the candidate score from the V-JEPA 2 scan.

## How the segments were made

1. The original 46 clips (30 "on tracks", 16 "normal") were labelled by hand. Each was located in
   its source recording; four duplicated "normal" files were removed.
2. All 23 recordings were scanned with frozen V-JEPA 2 features (ViT-L, one 2 s window per second).
   A **candidate** was emitted wherever some patch of the danger zone stayed different from that
   camera's median for ≥ 3 s, at a sensitive threshold. This produced 272 candidates; the 37 that
   overlapped the original clips were not re-reviewed.
3. A reviewer labelled the remaining 235 candidates and wrote free-text notes on 126 of them.

## Caveats

- **Not exhaustive.** Only flagged stretches were reviewed. All 30 originally labelled stops were
  flagged, but other events in the recordings may not be. Don't treat unlisted time as "nothing
  happened".
- **Candidate bias.** The negatives here are hard negatives that a change detector flagged. They
  are not a random sample of normal traffic.
- **Mirrored video.** The camera overlay text reads mirrored: frames are horizontally flipped.
  This is consistent within the dataset.
- **Danger zones are hand-drawn** per camera setup and transferred between recordings. They
  include some area just before the rails, so "near" and "on" stops both fall inside them.
- **Privacy.** Public roads; vehicles and licence plates are visible. Share within the project
  only, and blur before any public release.
- **Splits.** Segments from the same recording are correlated. Split by recording, or hold out a
  whole site.
