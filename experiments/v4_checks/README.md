# Checks on dataset v4 ("Tier 1", 2026-10-15)

Dataset `railway_crossing_stops_v4` = v3 + 38 V-JEPA candidates labelled by R. Gonzalez (27 alarm-worthy). Scorable
clips: 117 on the tracks, 157 too close, 280 safe. Track 1, continuous 3.8 h unless noted. All zones drawn by hand.

## 1. Honest test of the Track 1 settings (`heldout_results.md`)

28 settings (footprint x zone x "too close" rule). Choosing the setting without the recording, or crossing, it is
scored on:

| Policy | Setting used | Recall | False alarms / h |
|---|---|---|---|
| Merged | E8 as fixed | 0.90 (246/274) | 2.1 |
| Merged | chosen leave-one-recording-out (best F1, or best recall with <= 3 false/h) | 0.90–0.91 | 2.1 |
| Merged | chosen cross-site (best F1) | 0.89 | 1.9 |
| On-track | E8 as fixed | 0.73 (85/117) | 3.4 |
| On-track | chosen in-sample (what E19 reported) | 0.80 | 3.7 |
| On-track | chosen leave-one-recording-out / cross-site | 0.73–0.76 | 2.9–4.8 |

- **The merged-policy result holds on unseen recordings**: about 0.90 recall at 2.1 false alarms/h.
- **The on-track gains of fixes 1+2 mostly vanish when tested honestly** (0.80 in-sample, 0.73–0.76 held out).
- Choosing for maximum recall alone picks the loosest rule (distance 1.0): 0.95 recall but 11 false alarms/h.

## 3. Older experiments re-scored on v4

| Experiment | v2 result | v4 result |
|---|---|---|
| E8 YOLO + geometry, merged | 0.93 · 5.3/h | **0.90 · 2.1/h** |
| E8, on-track | 0.75 · 3.4/h | 0.73 · 3.4/h |
| E13 Gael's pipeline (13 rec.), merged, clips | recall 0.28, 29% of safe clips alarmed | recall 0.28 (35/125), 28%; false alarms 29.0/h vs YOLO's 1.9/h on the same recordings |
| E14 best simple gate (ResNet-18), AUC alarm-worthy vs safe | 0.88 | 0.81 (V-JEPA 0.66) |
| E16 fix 1, cut-off-box rule, on-track | 0.79 · 3.7/h | 0.77 · 3.7/h |
| E17/E19 fix 2 drawn too-close areas, merged | 0.95 · 6.1/h | 0.93 · 5.0/h |
| E18 fix 3, stricter standing still (IoU 0.7), on-track | 0.72 · 1.6/h | 0.67 · 1.9/h (still loses real stops: stays rejected) |
| E20 David, 4 excerpts: A shipped / B no latch / E8 | 17/17 · 5/6 safe alarmed / 14/17 · 1/6 / 15/17 · 0/6 | 22/22 · 14/17 / 18/22 · 3/17 / 17/22 · 0/17 |
| E7 learned classifier, merged F1 (clips, leave-one-recording-out) | 0.92 | 0.93 (rule 0.93) |
| E7 learned classifier, on-track vs rest (clips) | F1 0.86 | **F1 0.82, recall 0.84** vs rule 0.77 / 0.73 |
| E7 + E29 V-JEPA / ResNet scores | — | no gain (merged 0.93, on-track 0.81) |

Files: `*_v4.md` next to each original result. The scripts take `RCS_DATASET` / `RCS_TAG` (`experiments/dsconfig.py`);
with nothing set they reproduce the v2 runs.

## 4. Error audit on v4 (`error_audit_cases_v4.json`, drawings in `data/error_audit_v4/`)

| | v2 | v4 |
|---|---|---|
| Missed alarm-worthy (merged) | 11 | 28 |
| Missed on-track | 26 | 32 |
| False alarms (merged) | 20 | 8 |

- **Most new misses are "too close" vehicles stopped just past, or on, the stop line.** Their footprint is more than 0.75
  box-heights from the rails, so the distance rule calls them safe. Several are at night at bicentennial DSCF0066.
- 7 misses are scoring artifacts: the alarm comes after the clip ends.
- On-track misses: geometry judges them "too close" (26), as before.

## 2. Too-close areas (`data/tier1_v4/areas/*.jpg`)

Compared with the distance rule, the drawn areas catch **35 real events it misses** (18 in the bicentennial foreground
lane) and add **13 false alarms**. Most of those false alarms fall on clips labelled "moving, On another road" by
R. Gonzalez (the default note), at the 10th far corner where the written rule says "too close". Settle those ~22 clips
before redrawing.

## 5. Reviewer agreement

Blind page with 19 of R. Gonzalez's clips: `data/railwayvids_work/review_agreement_20/index.html`. It saves
`agreement_labels.json`; then run `experiments/v4_checks/agreement_page.py --score`.

## 3b. V-JEPA / ResNet with the labelled normal (E29) on v4 (`e14_e29_v4_results.md`, `experiments/vjepa_normal/e30_results_v4.md`)

How well each score separates labelled clips (AUC, alarm-worthy vs safe):

| | V-JEPA 2 | ResNet-18 |
|---|---|---|
| E14: 40 moments, same video, old rail zone | 0.66 | 0.81 |
| E29: 40 moments, same video, rail zone + too-close areas | 0.78 | 0.91 |
| E29: clear normal from other recordings | 0.88 | 0.93 |
| E29: clear + traffic bank | 0.89 | 0.89 |
| E29: classifier on labelled seconds | **0.92** | 0.91 |

As a gate on YOLO + geometry (alone: 0.90 recall, 2.1 false alarms/h), threshold set on one crossing, tested on the other:

| Gate | V-JEPA 2: recall · false/h | ResNet-18: recall · false/h |
|---|---|---|
| old normal (40 moments) | 0.79 · 0.8 | 0.76 · 0.0 |
| clear normal | 0.76 · 0.3 | 0.77 · 0.0 |
| clear + traffic bank | 0.85 · 0.8 | **0.86 · 0.3** |
| classifier | 0.84 · 0.0 | 0.84 · 0.0 |

- The labelled normal helps V-JEPA most (AUC 0.66 -> 0.89–0.92). Looking at the too-close areas as well as the rail zone
  also helps (0.66 -> 0.78 with the same 40-moment normal).
- No score tells on-track from too close better than about 0.75 AUC.
- As a gate, every version still costs real events (0.90 -> 0.84–0.86 at best). Better used as a confidence level than
  as a filter.
