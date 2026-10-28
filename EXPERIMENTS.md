# Grade-crossing obstruction detection: experiments and results

**Author:** Sergei Chuprov · **Period:** 2026-09-30 to 2026-10-19 · all times are local (CDT)

**Task:** alarm when a vehicle **stops on the railway tracks** (or, under the merged policy, **stops
too close to them**) for more than 3 s, and when any other object (including unknown classes)
obstructs the tracks, from fixed-camera video, ideally in real time.

**Start here**
- **Runnable pipelines:** [`pipelines/README.md`](pipelines/README.md): YOLO only, V-JEPA only,
  V-JEPA + YOLO, occupancy monitor.
- **Where every experiment is and how to run it:** [`experiments/README.md`](experiments/README.md) (E1–E45).
- **Labelled dataset:** `railway_crossing_stops_v4` (557 clips; earlier v2 / v3 kept), on the project Google Drive. Its README describes every file.
- **Research notes:** [`docs/research_grade_crossing_detection.md`](docs/research_grade_crossing_detection.md),
  [`docs/research_video_sensemaking.md`](docs/research_video_sensemaking.md).

---

## Overall comparison

Methods D–G were measured on the **railwayvids** data: 2 sites, 23 recordings,
3.8 h. "Merged" means ALARM on a stop **on the tracks OR too close**, which was the better policy
(see E6). "On-track" means ALARM only for stops on the tracks.

| Method (pipeline) | Training | Merged policy F1 / recall / precision | On-track policy F1 / recall | Continuous 3.8 h: recall · false alarms/h (merged) | Notes |
|---|---|---|---|---|---|
| A. Occupancy monitor (`pipelines.occupancy`), no detector | none | — (clip test: recall 0.77, FA rate 0.25, AUC 0.76) | — | not run | weak at night / glare (E4) |
| B. Occupancy monitor + YOLO | none | — (clip test: recall 0.87, FA rate 0.38, AUC 0.82) | — | not run | E4 |
| C. V-JEPA persistence score alone (`pipelines.vjepa_only`) | none | AUC 0.73 · F1 0.66 / 0.60 / 0.72 | F1 0.51 / 0.60 | finds candidates; precision 0.24 on-track (E5) | can't localise on vs. near the rails |
| D. **YOLO geometry** (`pipelines.yolo_only`) | 1 threshold (0.75), tuned on the other site | **F1 0.94 / 0.91 / 0.96** (segments) | F1 0.80 / 0.72 | **0.93** · 5.3 | **best recall** |
| E. **V-JEPA gate + YOLO geometry** (`pipelines.vjepa_yolo`) | as D | same as D on segments (E6 used V-JEPA-found segments) | as D | 0.84 · **1.3** | fewer false alarms, misses 16 real events |
| F. Learned classifier on V-JEPA + YOLO features (`experiments/…/evaluate_policies.py`) | gradient boosting on 249 labelled segments | F1 0.92 / 0.91 / 0.93 (unseen recording) | **F1 0.86 / 0.87** | not run | best on-track-only result |
| G. Zero-shot VLM, Qwen3-VL-8B (`experiments/vlm/run_vlm.py`), raw frames / zone highlighted | none | F1 0.74 / 0.92 / 0.62 · 0.75 / 0.99 / 0.60 (= the "always alarm" baseline, 0.74) | F1 0.02 / 0.00 | not run | answers "too close" on 86–97% of clips (E9) |
| H. Zero-shot VLM, prompt variants: tight wording / per-vehicle box / both (`experiments/vlm/run_vlm_v2.py`) | none | F1 0.00 / 0.75 / 0.01 | F1 0.00 | not run | answer follows the wording: all "safe" or all "too close" (E10) |
| I. YOLO geometry + zero-shot VLM verifier (`experiments/vlm/run_verifier.py`) | none | — | — | suppress: 0.03 · 0.0 / downgrade: 0.93 · 5.3 | rejects 97% of real alarms; descriptions call stopped vehicles "moving" (E11) |
| J. LoRA-fine-tuned VLM, Qwen3-VL-8B on 3×2 frame grids (`experiments/vlm/lora_cv.py`) | LoRA on ~230 clips per fold | F1 0.19 / 0.11 / 0.75 (5-fold by recording); 0.48 (site split) | F1 0.16 / 0.10 | not run | collapses to one constant answer per model (E12) |

**Conclusions**
1. **The merged policy is much easier** than on-track-only: F1 0.94 vs 0.80 for the same rule. The
   hardest boundary, "on the rail" vs "just before it", disappears (E6).
2. **Where the vehicle stands matters more than how unusual the scene looks.** A detector footprint
   checked against the rail band beats every appearance or anomaly score we tried (V-JEPA standard or
   high-res, pixel persistence, occupancy cells) (E4–E7).
3. **V-JEPA in front of YOLO trades recall for precision.** False alarms fall from 5.3 to 1.3 per
   hour, but 16 of 169 real events are lost (recall 0.93 → 0.84) (E8). For a safety alarm, run YOLO
   geometry on everything. Keep V-JEPA (or the occupancy monitor) **in parallel**, not as a gate, for
   objects YOLO can't name (debris).
4. **Bigger detector, stabilisation, high-res V-JEPA: no gain** (E7). The remaining errors are
   geometry: zone extent per camera framing, and box-based ground contact.
5. **Adaptive background subtraction absorbs stopped cars.** MOG2 loses the car within 5 s and KNN
   within 8 s (E1). Every approach here uses a fixed or selectively updated per-camera reference instead.
6. **Gate arms** were the dominant false-alarm source on the low-angle YouTube clips (E2). Gate-state
   handling was deliberately out of scope.
7. **A zero-shot VLM can't make the on/near-the-rails judgement** (E9). Qwen3-VL-8B answers "too
   close" for almost every clip and never reports a vehicle over the rails. Its F1 equals always
   alarming. **Highlighting the danger zone made it worse:** it says "too close" even more (false-alarm
   rate 0.78 → 0.93; 3-class accuracy 0.30 → 0.26, McNemar p = 0.036).
8. **Better prompts don't fix it** (E10). With tighter wording ("safe" as the default) the model
   answers "safe" for all 290 clips. With a box on one vehicle it answers "too close" for 284. It never
   reports a boxed vehicle as over the rails, although 36% are. The answer is set by the prompt's
   framing, not by the image. Zero-shot use for this decision is ruled out; LoRA fine-tuning and a
   verifier/description role are the remaining VLM options (E11, E12).
9. **As a verifier of geometry alarms, the zero-shot VLM rejects almost everything** (E11): 141 of 146
   real alarms, calling clearly stationary vehicles over the rails "moving, away from the rails". Letting it
   suppress alarms would cut recall to 0.03; as a priority filter it has no discriminating power. Only the
   vehicle type in its descriptions is reliable.
10. **LoRA fine-tuning on our labels doesn't rescue the VLM** (E12). It was tested on recordings it never saw (5-fold) and on the unseen site.
   - It learns label frequencies, not the scene. The training loss flattens at the class-prior level.
   - Each model then gives a near-constant answer: "safe" on 266/290 clips (5-fold), and "on track" for every 10th clip / "safe" for every bicentennial clip (site split).
   - 5-fold merged F1 is 0.19, against 0.94 for YOLO geometry.
   - **Caveat:** on this Mac the 6 frames had to be tiled into one 960×360 image (320×180 per frame) to fit in memory. That's probably too little resolution to see whether a car is over a rail.

**Not yet measured:** unknown-object (debris) detection rates (there is no labelled debris set yet),
edge-hardware speed, more than 2 sites.

---

## Data

| Name | What | Used in |
|---|---|---|
| **Team clips** | 8 YouTube/CCTV clips (`clip01`–`clip08`, 7.9 min total, 640×360 or 1772×872) from `dataset-pipeline/data/manifests/videos.yaml`. Positives: an SUV on the crossing (clip01) and a van trapped ~3 s before impact (clip07/08, the same event from two cameras). Negatives: gate cycles and trains (clips 02–06). Hand-drawn zones: `occupancy_monitor/zones/`; labels: `occupancy_monitor/ground_truth/` | E2, E3 |
| **railwayvids** | 2 sites (10th, bicentennial), fixed elevated cameras, 1280×720, 25/30 fps. 23 unedited ~10-min recordings (3.8 h): 14 day, 3 dusk (1 storm), 6 night IR. 30 `ontracks` + 16 unique `normal` labelled 11-s clips (4 duplicate normal files removed) | E4–E8 |
| **railway_crossing_stops_v1** | 281 labelled segments = 46 original clips + 235 V-JEPA candidates reviewed by S. Chuprov (2026-10-02 11:01) | E5–E7 |
| **railway_crossing_stops_v2** | v1 + 74 YOLO-only alarms reviewed by S. Chuprov (2026-10-03 21:39) = 355 segments | E8 |

**Danger zones for railwayvids:** hand-drawn for 4 camera setups (10th day/night, bicentennial
day/night) and transferred to each recording by ORB + RANSAC between median backgrounds
(`experiments/railwayvids/make_zones.py`, `experiments/railwayvids/zones/`).

**Scoring classes:**
- **On-track:** `on_track_full`, `on_track_partial`, `on_track_slow_long`.
- **Too close:** `near_foul_zone`, `near_exit_side`.
- **Safe:** waiting behind the stop line, moving traffic, the cross road.
- **Excluded:** `near_unspecified`, `unsure`. Sub-labels are derived from the reviewer's notes
  (`experiments/railwayvids/dataset/derive_labels.py`).

## Environments
- **Hardware:** Apple M4 Pro, 24 GB, macOS (MPS GPU).
- `.venv`: Python 3.12, numpy 2.5.3, opencv-python 5.0.0.93, pyyaml, pytest, imageio-ffmpeg.
  Occupancy monitor, data preparation, dataset builder.
- `gaels_branch/.venv`: torch 2.12.1, ultralytics 8.4.115, opencv-python 4.13.0.92. **All YOLO runs**
  (E2 detector variant, E4 detector variant, E6–E8).
- `.venv-vjepa`: torch 2.14.0, transformers 5.18.0, scikit-learn, matplotlib. **All V-JEPA runs and
  all scoring scripts.** It now also has ultralytics 8.4.115 for the `pipelines/` commands.
- **Models (all used as released, none fine-tuned):**
  - V-JEPA 2 ViT-L `facebook/vjepa2-vitl-fpc64-256` (Meta, self-supervised);
  - YOLO11n and YOLO11m, COCO-pretrained (Ultralytics);
  - ByteTrack (algorithmic tracker).

---

## E1. Occupancy monitor: synthetic scenes and the background-absorption demo
- **When:** 2026-09-30, 09:30–11:10. The suite was re-run on 2026-10-03 for this report (see the status below).
- **What:** the occupancy monitor (`occupancy_monitor/crossing_monitor`) compares the zone cell by cell
  with an empty-crossing reference (ratio roughness, NCC, chroma). It adds per-cell dwell timers in
  seconds, a stability gate, selective reference update, reference-anchored frame alignment, and
  optional YOLO + ByteTrack for labels, train pause and occlusion.
- **Run:**
  ```bash
  cd occupancy_monitor && pytest -q                                   # synthetic behaviour tests
  python benchmarks/absorption_demo.py --stop 180 --fps 10            # car stops 180 s
  ```
- **Data:** synthetic scenes from `crossing_monitor/synth.py`: empty, pass-through, bumper-to-bumper
  traffic, stopped car, 10-min stop, 30×24 px debris, lighting ramp, shadows, jitter, train, occluder.
- **Results:**
  - All tests pass (33 tests; status of the 2026-10-03 re-run in the appendix).
  - A stopped car alarms about 11 s after stopping (10 s dwell + 1 s stability lag), and a 10-min stop is held for 596 s.
  - Traffic, lighting changes, shadows and jitter stay CLEAR.
  - **Absorption demo:** MOG2 loses the stopped car's blob after **5 s** and KNN after **8 s** (OpenCV
    defaults, standing in for SuBSENSE, which can't be built on macOS). The occupancy monitor holds ALARM for all 180 s.
- **Conclusion:** a fixed or selectively updated reference is required for "stopped" detection.
  Adaptive background subtraction (the original SuBSENSE pipeline) absorbs stopped vehicles.

## E2. Occupancy monitor on the 8 team clips
- **When:** 2026-09-30, 09:46–11:10 (final run 11:10).
- **Run:** `cd occupancy_monitor && python benchmarks/run_benchmark.py [--videos]` (variants in `benchmarks/clips.yaml`).
- **Data:** team clips; temporal-median bootstrap reference (no verified-empty frames).
- **Results** (7.9 min; 3 positives, 2 of them the same event):

| Variant | clip01 SUV: time to alarm | clip07/08 (3 s stop) | False alarms | of which gates down | Slowest clip |
|---|---|---|---|---|---|
| Occupancy only | 26.1 s (it manoeuvres) | missed | 12 | 12 | 72 fps |
| + YOLO11n + ByteTrack | **10.2 s** | missed | 13 | 12 | 41 fps |
| + YOLO, alarm at 3 s | 3.2 s | missed | 33 | 31 | 43 fps |

- **Conclusion:** works on the target event. Lowered gate arms cause almost all false alarms on
  low-angle footage (gate handling deferred). The 3-second van stops are a threshold-policy question.

## E3. V-JEPA 2 features on the team clips (separability check)
- **When:** 2026-09-30, 13:00–13:15.
- **Run:** `python experiments/vjepa_team_clips/vjepa_features.py && python experiments/vjepa_team_clips/vjepa_analysis.py`.
- **Data:** team clips, 460 two-second windows (16 frames each, 1 s hop), labelled normal / gates down / train / stopped.
- **Results:** leave-one-clip-out 5-NN balanced accuracy 0.45–0.52 (chance 0.25).
  - Train recall 0.93–0.98.
  - Stopped-vehicle recall 0–0.04, but that class couldn't really be tested (one usable clip).
  - Features cluster by camera first.
  - Zone-averaged features dilute small objects.
  - Details: `experiments/vjepa_team_clips/VJEPA_FINDINGS.md`.
- **Conclusion:** promising for scene-wide events; it needs per-camera normalisation and data with stops.

## E4. railwayvids clip test: V-JEPA persistence vs pixel baseline vs occupancy monitor
- **When:** 2026-10-01, 13:41–14:05.
- **Run:**
  ```bash
  python experiments/railwayvids/match_clips.py && python experiments/railwayvids/make_refs.py && python experiments/railwayvids/make_zones.py
  python experiments/railwayvids/vjepa_extract.py
  python experiments/railwayvids/occupancy_eval.py [--detector weights/yolo11n.pt]
  python experiments/railwayvids/vjepa_eval.py
  ```
- **Data:** the 46 unique labelled clips (30 on-tracks, 16 normal). Each clip uses its own source
  recording as the camera reference: the median image for the occupancy monitor, and the per-patch
  median of V-JEPA features over 40 windows.
- **Results** (`experiments/railwayvids/vjepa_eval_results.txt`):

| Score | Training | AUC [95% CI] | AUC 10th / bic | Threshold transferred between sites (bal. acc.) |
|---|---|---|---|---|
| V-JEPA persistence (3 consecutive windows) | none | **0.99 [0.97–1.00]** | 1.00 / 1.00 | 0.87 / 0.95 |
| V-JEPA any (max distance) | none | 0.91 [0.82–0.98] | 0.97 / 0.82 | 0.73 / 0.93 |
| Pixel persistence | none | 0.89 [0.78–0.97] | 0.89 / 0.97 | 0.75 / 0.68 |
| Occupancy monitor | none | 0.76 [0.54–0.93] | 0.73 / 0.80 | recall 0.77, FA rate 0.25 at 3 s |
| Occupancy monitor + YOLO (after footprint fix) | none | 0.82 [0.66–0.96] | 0.86 / 0.76 | recall 0.87, FA rate 0.38 |

- **Also fixed:** the detector's single foot point treated cars parked across a thin, oblique
  zone as occluders. It now uses the bottom-quarter footprint, and bicentennial recall went from 7/15 to 11/15.
- **Conclusion:** on clean clips, V-JEPA + per-camera reference + persistence separates stops almost
  perfectly. **E5 shows this does not hold on continuous footage.**

## E5. Continuous V-JEPA scan of all recordings + human review of candidates
- **When:**
  - scan 2026-10-01, 14:34–16:25;
  - review page 16:26;
  - review completed 2026-10-02, 11:01 (235 candidates);
  - analysis re-run as a script on 2026-10-03.
- **Run:**
  ```bash
  python experiments/railwayvids/vjepa_scan.py                 # one 2-s window per second, all 23 recordings
  python experiments/railwayvids/make_review.py --threshold 0.25
  python experiments/railwayvids/candidate_score_analysis.py   # -> candidate_score_results.txt
  ```
- **Data:** 3.8 h → 272 candidates; 37 overlapped original clips. The other 235 were labelled
  (57 stop, 85 near, 87 moving, 6 unsure; 126 with notes).
- **Results:**
  - All 30 original on-track stops were flagged.
  - On the reviewed candidates the V-JEPA score separates the labels poorly:

| AUC | V-JEPA score | Candidate duration |
|---|---|---|
| stop vs moving | 0.61 | 0.80 |
| stop vs near | 0.52 | 0.61 |
| near vs moving | 0.58 | 0.68 |

  - **Precision:** 24% of candidates are on-track stops, and 60% are on-track or near.
  - **Raising the threshold:** at 0.35, 34% of the remaining candidates are on-track, but only 17 of 57 on-track stops are kept.
- **Conclusion:** V-JEPA finds "something stopped", but its 80×45 px patches can't tell "on the rail"
  from "a metre before it". That makes it a candidate generator, not a decider.

## E6. Alarm policies: three-level vs merged; detector-footprint geometry; learned classifiers
- **When:**
  - YOLO detections 2026-10-02, 11:30–11:48;
  - first comparison 11:53;
  - final run including high-res V-JEPA features 14:06.
- **Run:**
  ```bash
  python experiments/railwayvids/geometry/detect_segments.py          # YOLO11n 960 px + ByteTrack, 5 fps, all 281 segments
  python experiments/railwayvids/geometry/evaluate_policies.py        # -> policy_results.txt
  ```
- **Data:** v1 dataset, 249 scored segments (87 on-track, 52 too close, 110 safe) from 23 recordings.
  Learned models were tested on an **unseen recording** (leave-one-recording-out) or an **unseen site**.
- **Results:**

| Method | On-track: F1 / recall / FA rate | Merged: AUC / F1 / recall / FA rate |
|---|---|---|
| V-JEPA score (thr 0.30) | 0.51 / 0.60 / 0.40 | 0.73 / 0.66 / 0.60 / 0.29 |
| Flagged duration (6 s) | 0.63 / 0.82 / 0.41 | 0.81 / 0.75 / 0.75 / 0.31 |
| High-res V-JEPA zone (thr 0.30) | 0.64 / 0.80 / 0.38 | 0.77 / 0.72 / 0.71 / 0.31 |
| Geometry v1 (tracker IDs, close ≤ 0.5) | 0.74 / 0.64 / 0.05 | 0.91 / 0.88 / 0.79 / 0.02 |
| Geometry v2 (ID-free stationarity, close ≤ 0.5) | 0.80 / 0.72 / 0.04 | 0.94 / 0.92 / 0.88 / 0.03 |
| **Geometry v2, threshold tuned on the other site (0.75 at both)** | — | **0.96 / 0.94 / 0.91 / 0.05** |
| Logistic regression, unseen recording | 0.84 / 0.84 / 0.09 | 0.94 / 0.88 / 0.81 / 0.05 |
| **Gradient boosting, unseen recording** | **0.86 / 0.87 / 0.08** | 0.94 / 0.92 / 0.91 / 0.08 |
| Gradient boosting, unseen site | 0.86 / 0.90 / 0.10 | 0.95 / 0.92 / 0.91 / 0.07 |

- **Three classes** (safe / too close / on track): macro-F1 0.73 for the rule, 0.75 learned. Most
  confusions are between on-track and too close.
- **Permutation importance:** footprint distance to the rail band dominates (0.37); every V-JEPA feature is ≤ 0.01.
- **End to end over 3.8 h** (V-JEPA candidates → geometry v2): merged 26.5 alarms/h, 0.8 false/h,
  97/109 caught. The many true alarms are mostly too-close stops at these busy intersections.
- **Conclusion:** the merged policy plus footprint geometry is the best design. ID-free stationarity
  adds +9 points of recall over tracker IDs.

## E7. Improvements tried: frame stabilisation, larger detector, high-res V-JEPA
- **When:**
  - high-res V-JEPA (2×2 tiles) 2026-10-02, 11:31–13:33;
  - YOLO11n + stabilisation 12:53–13:17;
  - YOLO11m 1280 px 13:31–13:48;
  - YOLO11m + stabilisation 13:48–14:09;
  - comparison 14:10.
- **Run:**
  ```bash
  python experiments/railwayvids/geometry/vjepa_tiles.py
  python experiments/railwayvids/geometry/detect_segments.py --stabilize --out-name detections_n960_stab --device cpu
  python experiments/railwayvids/geometry/detect_segments.py --weights weights/yolo11m.pt --imgsz 1280 --device mps --out-name detections_m1280 [--stabilize]
  for d in detections detections_n960_stab detections_m1280 detections_m1280_stab; do python experiments/railwayvids/geometry/evaluate_policies.py --detections $d; done
  python experiments/railwayvids/geometry/compare_detectors.py        # -> detector_comparison.txt
  ```
- **Results** (same 249 segments):

| Detector | Merged geometry v2: F1 / recall / FA | On-track geometry v2: F1 / recall / FA | Merged recall night / storm / shake | Learned (GB) merged F1 |
|---|---|---|---|---|
| **YOLO11n 960 px** | **0.94 / 0.91 / 0.05** | **0.80 / 0.72 / 0.04** | 23/25 · 3/6 · 3/6 | 0.92 |
| YOLO11n + stabilised | 0.93 / 0.91 / 0.05 | 0.79 / 0.71 / 0.04 | 23/25 · 2/6 · 2/6 | 0.93 |
| YOLO11m 1280 px | 0.90 / 0.90 / 0.12 | 0.77 / 0.70 / 0.06 | 22/25 · 2/6 · 2/6 | 0.91 |
| YOLO11m 1280 px + stabilised | 0.90 / 0.90 / 0.12 | 0.77 / 0.70 / 0.06 | 22/25 · 2/6 · 2/6 | 0.92 |

  High-res V-JEPA (40×22 px patches): AUC on-track 0.68 → 0.76, merged 0.73 → 0.77.
- **Conclusion:** no gain.
  - Shake is ≤ 10 px (median 0.3 px), and ID-free grouping already tolerates it.
  - YOLO11m finds about 20% more (mostly parked or distant) vehicles, so more false alarms.
  - The storm misses are **geometry**: in `10th_DSCF0348` the zone's far end stops short of where vehicles stop.

## E8. YOLO only vs V-JEPA + YOLO on the full 3.8 h
- **When:**
  - YOLO on all recordings 2026-10-03, 15:36–15:47;
  - comparison 15:47;
  - review of the 74 YOLO-only alarms completed 21:39;
  - final scoring 21:45 (re-run as a script on 2026-10-03).
- **Run:**
  ```bash
  python experiments/railwayvids/geometry/yolo_continuous.py --device mps
  python experiments/railwayvids/geometry/yolo_only_eval.py --review     # builds the review page for unlabelled alarms
  python experiments/railwayvids/geometry/yolo_only_final.py             # -> yolo_only_final_results.txt
  ```
  Equivalent per-video commands: `pipelines.yolo_only.run` and `pipelines.vjepa_yolo.run`.
- **Data:** all 23 recordings. Scored against the v2 labels: the dataset segments plus the 74 YOLO-only
  alarms, of which 15 are on-track, 15 too close, 11 moving, and 33 near without a note (excluded).
- **Results** (`experiments/railwayvids/geometry/yolo_only_final_results.txt`):

| Policy | System | Alarms/h | Real/h | False/h | Precision | Recall (known real events) |
|---|---|---|---|---|---|---|
| Merged | **YOLO only** | 55.4 | 38.7 | 5.3 | 0.88 | **158/169 = 0.93** |
| Merged | V-JEPA + YOLO | 36.6 | 32.6 | **1.3** | **0.96** | 142/169 = 0.84 |
| On-track | **YOLO only** | 22.3 | 16.4 | 3.4 | 0.83 | **76/102 = 0.75** |
| On-track | V-JEPA + YOLO | 19.4 | 15.6 | 1.9 | 0.89 | 73/102 = 0.72 |

- **Conclusion:** V-JEPA's gate removes about 4 false alarms/h but loses 16 real events, mostly
  too-close stops just outside the zone patches it watches. Use YOLO geometry for vehicles, and run
  V-JEPA or occupancy in parallel for non-vehicle obstructions.

## E9. Zero-shot VLM: raw frames vs danger zone highlighted
- **When:** 2026-10-03, 23:26 to 2026-10-04, 02:16.
  - The run paused while the Mac slept (23:36–01:31, brief wakes only).
  - It resumed under `caffeinate`.
  - Model time was about 6 s per call, 580 calls.
- **What:** Qwen3-VL-8B-Instruct, 4-bit, run **locally** with MLX (`mlx-community/Qwen3-VL-8B-Instruct-4bit`, mlx-vlm 0.7.4).
  Greedy decoding; no training or prompt tuning.
- **Input:** 6 frames evenly spaced across each labelled event, 640×360, with their times. The
  prompt defines on_track / too_close / safe and asks for JSON (`label`, `stopped_vehicle`,
  `vehicle_over_rails`, `confidence`, `reason`); see `experiments/vlm/run_vlm.py`.
  - **A:** raw frames.
  - **B:** the same frames with the rail band shaded red and outlined, plus one sentence explaining the red area.
- **Run:**
  ```bash
  python experiments/vlm/run_vlm.py            # both conditions, resumable -> data/vlm_runs/<model>/results.jsonl
  python experiments/vlm/analyze_vlm.py        # -> experiments/vlm/vlm_results_Qwen3-VL-8B-Instruct-4bit.md
  ```
- **Data:** the 290 scorable segments of `railway_crossing_stops_v2` (102 on-track, 67 too close, 121 safe).
- **Results:**

| Policy | Condition | F1 | Recall | Precision | FA rate |
|---|---|---|---|---|---|
| Merged | A: raw frames | 0.74 | 0.92 | 0.62 | 0.78 |
| Merged | B: zone highlighted | 0.75 | 0.99 | 0.60 | 0.93 |
| Merged | trivial: always alarm | 0.74 | 1.00 | 0.58 | 1.00 |
| On-track | A / B | 0.02 / 0.00 | 0.01 / 0.00 | — | 0.00 / 0.00 |
| Merged, same 249 clips | YOLO geometry v2 (E6) | **0.94** | 0.91 | **0.96** | **0.05** |

  - **3-class accuracy:** A 0.30, B 0.26.
  - **Answers:** A gave too_close 249 / safe 40 / on_track 1; B gave too_close 281 / safe 9.
  - **The "over the rails" field was false on effectively every clip** (102 on-track clips; recall 0.01 in A, 0.00 in B).
  - **Paired test (McNemar):**
    - merged decision: 19 clips where only A is right vs 12 where only B is right (p = 0.28);
    - 3-class label: 20 vs 8 (p = 0.036).
  - **Night, raw frames:** fewer false alarms (FA 0.31); otherwise similar across sites and conditions.
  - Full tables: `experiments/vlm/vlm_results_Qwen3-VL-8B-Instruct-4bit.md`.
- **Conclusion:**
  - **Out of the box, this VLM has no usable signal for the decision.** It recognises that vehicles
    are near or stopped at the crossing, but it can't place them relative to the rails. Its default answer is "too close".
  - **Highlighting the zone doesn't help reasoning.** It biases the model further towards proximity
    answers, and is significantly worse on the 3-class label.
  - **Next, if VLMs are pursued:**
    - per-vehicle crops from the YOLO candidate, with Set-of-Mark boxes;
    - a larger or cloud model;
    - LoRA fine-tuning on these 355 clips;
    - or using the VLM only to describe and verify events that the geometry rule raised.

## E10. VLM prompt variants: tight wording, per-vehicle box, both
- **When:** 2026-10-04, 13:45–15:12 (870 calls, ~5.7 s each). The Mac was kept awake with `caffeinate`.
- **What:** the same model, clips and 6 frames as E9 condition A (no red zone), with three prompt variants run one after another:
  - **T (tight wording):** "safe" is listed first and is the default. "too_close" = stopped, bumper past
    the stop line, within ~1–3 m of the nearest rail. "on_track" = stopped with any part over or between the rails.
  - **V (per-vehicle):** one YOLO-detected vehicle is drawn as a green box labelled "1" at its detected
    position in each frame, and the question asks about vehicle 1 only (E9 definitions).
    - **How vehicle 1 is chosen:** among vehicles within 2 box-heights of the rail band, a stationary one closest to it;
      otherwise the one near the band longest; otherwise the vehicle closest to the band.
    - All 290 clips had a vehicle.
  - **TV:** the tight wording, asked about vehicle 1.
- **Run:**
  ```bash
  python experiments/vlm/run_vlm_v2.py --variants T V TV
  python experiments/vlm/analyze_vlm_v2.py       # -> experiments/vlm/vlm_prompt_variants_results.md
  ```
- **Results** (290 clips; prompts in `run_vlm_v2.py`):

| Condition | Merged F1 | Recall | FA rate | 3-class acc. | Answers safe / too_close / on_track |
|---|---|---|---|---|---|
| A: original (E9) | 0.74 | 0.92 | 0.78 | 0.30 | 40 / 249 / 1 |
| B: original + zone (E9) | 0.75 | 0.99 | 0.93 | 0.26 | 9 / 281 / 0 |
| T: tight wording | 0.00 | 0.00 | 0.00 | 0.42 | 290 / 0 / 0 |
| V: per-vehicle box | 0.75 | 1.00 | 0.95 | 0.25 | 6 / 284 / 0 |
| TV: tight + box | 0.01 | 0.01 | 0.00 | 0.42 | 289 / 1 / 0 |
| always alarm (trivial) | 0.74 | 1.00 | 1.00 | — | — |
| YOLO geometry v2, same 249 clips | **0.94** | 0.91 | **0.05** | — | — |

  - **3-class accuracy of 0.42** for T and TV is the share of safe clips: the model gives one answer to every clip.
  - **"stopped" vs YOLO:** with the box (V), the model's `stopped_vehicle` agrees with YOLO stationarity on 85% of clips.
  - **"over the rails" vs geometry:** `vehicle_over_rails` is true for 0% of boxed vehicles, while 36% have their footprint on the rail band.
- **Conclusion:**
  - The zero-shot model has no visual signal for "on or next to the rails". Its label follows the prompt's
    default: "safe" when told to be conservative, "too close" otherwise.
  - Per-vehicle marking helps it perceive whether a vehicle is stopped, but not where that vehicle is relative to the rails.

## E11. VLM as verifier and describer of geometry alarms
- **When:** 2026-10-04, 15:15–15:36 (209 calls, ~5.9 s model time each).
- **What:** every merged-policy alarm the YOLO geometry rule raised over the 3.8 h (E8, rebuilt identically: 209
  alarms). For each, 6 frames across the stop (capped at 15 s) from the original recording, with the
  vehicle that raised the alarm boxed green and labelled "1" at its detected position. The prompt says
  the system believes vehicle 1 is stopped on or too close to the tracks, and asks to confirm or reject plus
  give a one-sentence operator description (JSON; see `run_verifier.py`). Same model as E9/E10, zero-shot.
- **Run:**
  ```bash
  python experiments/vlm/run_verifier.py
  python experiments/vlm/analyze_verifier.py     # -> experiments/vlm/verifier_results.md
  ```
- **Data:** alarms matched to the v2 labels: 146 real, 20 false, 43 unlabelled; 169 known real events.
- **Results:**

| System | Alarms/h | False/h | Precision | Recall | Real alarms lost / downgraded |
|---|---|---|---|---|---|
| Geometry alone (E8) | 55.4 | 5.3 | 0.88 | 0.93 | 0 |
| Geometry + VLM, veto suppresses | 1.3 | 0.0 | 1.00 | **0.03** | 141 lost |
| Geometry + VLM, veto downgrades | 55.4 (1.3 high priority) | 5.3 | 0.88 | 0.93 | 141 downgraded (and 20 false) |

  - **Confirm rate:** real alarms 5/146 (3%), false alarms 0/20, unlabelled 0/43.
  - **Position answers for real on-track alarms:** `over_rails` 0/88, `next_to_rails` 11, `away_from_rails` 77.
  - **`vehicle_stopped`:** true for only 26/146 real alarms, although every alarmed vehicle stood still for at least 3 s.
  - **Inputs checked visually:** the box is correct, and the vehicle is visibly stationary over the rails.
- **Conclusion:**
  - Zero-shot, the VLM cannot verify these alarms. It neither notices that a vehicle's position is
    unchanged across frames nor places it on the rails.
  - Using its veto would destroy recall, and as a priority filter it has no discriminating power.
  - Its descriptions identify the vehicle type correctly but misstate what the vehicle is doing.

## E12. LoRA fine-tuning of the VLM, with held-out testing
- **When:**
  - 5-fold run 2026-10-04 16:19–21:48 (three background jobs because of the session's time limit;
    about 45 min of training per fold);
  - zero-shot grid baseline 21:00–21:48;
  - site split 22:19–23:26.
- **What:** Qwen3-VL-8B-Instruct (4-bit, MLX) with LoRA on the language model (rank 8, alpha 16, dropout 0.05,
  learning rate 1e-4, 2 epochs, batch 1, loss on the answer only, gradient checkpointing). All settings
  were fixed before any test result, and the same for every fold.
  - **Input:** the E9 condition-B frames (zone highlighted), **tiled into one 3×2 grid image of 960×360**
    (each frame 320×180). The E9 prompt says it is a grid, and the reply is just `{"label": ...}`.
  - **Why tiles:** training with 6 separate 640×360 images, or 448×252 images, ran out of the Mac's 24 GB on
    both the 8B and the 4B models. With the grid, peak memory was 14.8 GB.
- **Held-out testing:**
  - **5-fold:** split by recording (23 recordings, ~58 test clips per fold). Every clip is predicted by
    a model that never saw its recording.
  - **Site split:** train on one site, test on the other.
  - **Baseline:** the same model zero-shot on the identical grids.
- **Run:**
  ```bash
  python experiments/vlm/lora_cv.py --model mlx-community/Qwen3-VL-8B-Instruct-4bit --frames-variant B --split cv5 --grid
  python experiments/vlm/lora_cv.py ... --split cv5 --grid --zero-shot
  python experiments/vlm/lora_cv.py ... --split site --grid
  python experiments/vlm/analyze_lora.py        # -> experiments/vlm/lora_results.md
  ```
- **Results** (290 clips):

| System | Merged F1 | Recall | Precision | FA rate | On-track F1 | 3-class acc. | Answers safe / too_close / on_track |
|---|---|---|---|---|---|---|---|
| Zero-shot, same grids | 0.74 | 1.00 | 0.58 | 1.00 | 0.00 | 0.23 | 0 / 290 / 0 |
| **LoRA, 5-fold by recording** | 0.19 | 0.11 | 0.75 | 0.05 | 0.16 | 0.43 | 266 / 0 / 24 |
| LoRA, train on one site / test on the other | 0.48 | 0.43 | 0.53 | 0.53 | 0.40 | 0.36 | test 10th: on_track ×137; test bicentennial: safe ×153 |
| E9 zero-shot, 6 separate frames | 0.75 | 0.99 | 0.60 | 0.93 | 0.00 | 0.26 | 9 / 281 / 0 |
| YOLO geometry v2 (same 249 clips) | **0.94** | 0.91 | 0.96 | 0.05 | 0.80 | 0.82 | — |

  - **Training loss:** about 0.3–0.5 → 0.09–0.16 in every fold, flattening within the first ~100 steps. That
    is the level reached by learning only how often each label occurs.
  - **LoRA vs zero-shot on the same grids (McNemar):**
    - 3-class label: LoRA right on 125 clips the baseline gets wrong, the reverse on 67 (p < 0.001).
    - Merged decision: LoRA right on 115, the baseline on 151 (p = 0.03).
  - **A faint signal:** when the 5-fold model flags a clip, 75% are real alarm-class clips (base rate 58%),
    but it flags only 24 of 290.
- **Conclusion:**
  - With ~230 training clips per fold and 320×180 frames, LoRA learns the label frequencies, not the
    geometry. The fine-tuned model becomes a near-constant classifier: mostly "safe", or a single label per
    model in the site split.
  - It doesn't come close to the detector-plus-geometry pipeline.
  - **What a fair second attempt would need:**
    - full-resolution crops around the danger zone instead of downscaled grids (more GPU memory than this Mac has);
    - more epochs or vision-tower adaptation;
    - and probably more labelled clips.

## Later experiments (E13–E45, 2026-10-06 to 2026-10-27)

Short entries. Each script's docstring gives its exact settings; the full write-up with figures is the extended report
(not in git). Track 1 = a vehicle stopped on / too close to the tracks; Track 2 = anything in the crossing area for
>= 3 s (gaps <= 2 s count). From E28 on, Track 1 is scored on datasets v3 / v4.

### E13. Gael's pipeline (SuBSENSE + blobs + DeepSORT), 2026-10-06
- **Run:** `experiments/gael_eval/run_gael.py --recording R` (real bgslibrary, see `BUILD_BGSLIBRARY.md`), then `analyze_gael.py`.
- **Data:** 13 of 23 recordings (2.1 h), 186 labelled clips (v2).
- **Results:** merged recall 0.28 (22/79) vs YOLO geometry 0.94. 57 misses: blob too big 29, too small 13, not foreground 15.
- **Conclusion:** the 3,800–10,000 px blob window loses most stops; it did alarm on the cardboard box (c076).

### E14. Simpler "something changed" detectors in V-JEPA's place, 2026-10-06
- **Run:** `experiments/anomaly/extract.py`, `deep.py`, `evaluate.py`.
- **Results:** ResNet-18 AUC 0.88 vs V-JEPA 0.69. As the gate in front of YOLO, at recall 0.84: 0.5 vs 1.3 false alarms/h.

### E15–E19. Error audit and geometry fixes, 2026-10-06
- **Run:** `experiments/railwayvids/geometry/error_audit.py`, `fix1_footprint.py`, `fix2_zones.py` (with
  `zone_tool/`), `fix3_still.py`, `fix12_combo.py`.
- **Results:**
  - YOLO caused only 5 of 57 E8 errors.
  - Fix 1 (masks / cut-off-box rule) and fix 2 (redrawn rail zone + too-close areas) together: on-track recall
    0.75 -> 0.84 at 2.7 false alarms/h (in-sample).
  - Fix 3 (stricter standing-still test) was rejected: it misses cars creeping onto the rails.

### E20. David's first pipeline, 4 alarm-hold rules, 2026-10-07
- **Run:** `experiments/david_v1/run_david.py`, `score_excerpts.py`.
- **Data:** 4 excerpts (15 min); COCO YOLO11n, since his fine-tuned weights are not in the repo.
- **Results:** his latch catches 17/17 but alarms on 5/6 safe clips. No rule beat YOLO geometry (15/17, 0/6).

### E21–E23. VLM: richer inputs, descriptions, debris, 2026-10-07/08
- **Run:** `experiments/vlm/run_vlm_v3.py` / `analyze_vlm_v3.py`, `run_vlm_describe.py`, `run_vlm_debris.py`.
- **Results:**
  - Best F1 0.79, with our own measurements in the prompt (the measurements alone score 0.88).
  - Danger scores don't separate the classes.
  - Debris is named correctly when the VLM is pointed at it (change-detector boxes or the empty view: 5/5, none made up
    on 5 clean frames).
  - Weather and time of day are reliable.

### E24–E27. Track 2: crossing occupied, 2026-10-08
- **Run:** `experiments/occupancy/make_gt_page.py`, `eval_occupancy.py`, `seg_models.py`, `auto_gt.py`,
  `make_review_page.py`, `eval_full.py`.
- **Data:** 600 seconds labelled by hand; 11 segmentation models compared; automatic truth for all 13,565 s (YOLO11s-seg
  and SegFormer-ADE20k agree; 581 seconds reviewed by hand, error 1.7% in a 299-second audit).
- **Results:** YOLO box bottoms in the area cover 97% of the alert time at 0.7 false min/h; night 87%.

### E28. Dataset v3, 2026-10-08/09
- **Run:** `experiments/railwayvids/dataset/build_v3.py`, `make_relabel_page.py`, `geometry/score_v3.py`.
- **What changed:** second reviewer (R. Gonzalez) plus adjudication of 83 clips; written "too close" rule; 519 segments.
- **Result:** E8 merged at 0.91 recall, 2.1 false alarms/h (12.5/h before adjudication).

### E29–E30. V-JEPA with a labelled normal view; gate; discovery; dataset v4, 2026-10-09 / 15
- **Run:** `experiments/vjepa_normal/extract.py`, `analyze.py`, `scores.py`, `gate_discover.py`; then
  `railwayvids/dataset/build_v4.py`.
- **Results:**
  - Danger vs normal traffic: AUC 0.67 -> 0.87 (clear + traffic bank); a classifier gets 0.96 (danger vs safe).
  - As a gate: false alarms 2.1 -> 0–1 per hour, but recall falls 0.90 -> 0.84–0.86.
  - Discovery: 38 new moments, 27 of them real (7 with no YOLO alarm). This makes v4 (557 segments).

### Tier 1 (`experiments/v4_checks/`, 2026-10-15)
- **Held-out settings:** merged 0.90–0.91 at 2.1/h, which holds. On-track: 0.80 in-sample but 0.73–0.76 held out.
- **Re-scored on v4:** Gael 0.28 (29 false/h); fix 3 still rejected; learned classifier on-track recall 0.84 vs the
  rule's 0.73.
- **Error audit (v4):** most misses are vehicles just past or on the stop line.
- **Drawn too-close areas:** +35 real events, +13 false alarms. Details in `v4_checks/README.md`.

### Tier 2 (`experiments/deployment_tests/`, 2026-10-15 / 18)
- **Live normal view:** a YOLO-empty rolling view needs no labels and matches the labelled one.
- **Confidence levels:** HIGH 99% correct; a V-JEPA check queue lifts recall 0.90 -> 0.95.
- **Alert hold:** not needed.
- **Night:** YOLO11m 98% (vs 87%); a mask-confidence cut removes most glare.
- **Pasted debris:** V-JEPA / ResNet vs a clear view find 92% / 90%; detectors and segmentation find 3–17%.
- **Fresh Track 2 test set (345 s):** automatic truth 99% right. Details in `deployment_tests/README.md`.

### E31. David's new pipeline, 2026-10-18
- **Run:** `experiments/david_v2/run_david_v2.py --recording R --zone rail|area` (his repo `gradecrossing-monitoring-cv`
  at 2ee9872, default settings), then `score_david_v2.py`.
- **Results:**
  - Track 1 (rail + too-close areas): recall 0.90 at 35 false alarms/h (E8: 2.1). It catches 26 events E8 misses;
    together they miss 2 of 274.
  - Track 2: 74% of alert time (YOLO box bottoms 97%).
  - 139 of its alerts fall at unlabelled moments; a review page is ready.

### E32. Classifiers on V-JEPA 2 / ResNet-18 features, 2026-10-19
- **Run:** `experiments/vjepa_normal/classifiers.py` (each backbone in its own process), v4 labels, leave-one-recording-out.
- **Compared:** logistic regression (E29), linear SVM, k-nearest neighbours, random forest, gradient boosting, MLP,
  logistic regression on 3 s, and an attentive probe over all area patches.
- **Results** (`classifiers_results.md`):
  - Per-second AUC danger vs safe 0.94–0.97 on V-JEPA, 0.94–0.95 on ResNet: the classifier matters little.
  - Best standalone alarm: attentive probe (V-JEPA 0.91 at 7.7 false/h; ResNet 0.93 at 7.2/h; logistic regression 13.5/h).
  - Best CHECK queue: k-nearest neighbours on V-JEPA, +13 events beyond YOLO at 11.9 items/h, 36% real (logistic
    regression +12, 15.9/h, 17%). The probe agrees with YOLO and adds only 4.
  - Trained on one crossing, tested on the other: AUC 0.71–0.92 for every classifier.
- **Follow-up, kNN in the full confidence-level pipeline** (`deployment_tests/check_queue_models.py`):
  - kNN adds no new events (a subset of the published queue's 14) but needs fewer items.
  - k=50 at threshold 0.6: +14 events, recall 0.95, 6.9 items/h (published queue 14.6/h); 5.4 vs 2.5 real events per
    10 items. Settings chosen on the same data.
  - The memory must come from the same camera setup: other-crossing memory adds only +1 to +3.

### E33. A local VLM reviewing the CHECK queue, 2026-10-19
- **Run:** `experiments/vlm/queue_review.py --prepare`, `--run 8B`, `--run 4B`, `--score` (Qwen3-VL, MLX 4-bit).
- **Items:** 60 queue items (logistic-regression and kNN queues) and 24 pasted-debris items + 6 controls. Shown the empty
  crossing + 3 frames with the zones outlined; asked to describe, then pick one of six categories.
- **Results** (`queue_review_results.md`):
  - As a filter it loses 4–5 of the 14 events the queue adds and drops only 36–47% of the false items.
  - Errors: zone-boundary calls, cars cut off at the frame edge at night, mixed traffic across 3 frames.
  - Keeps 88–96% of pasted debris but also 5 of 6 controls.
  - Useful as a description for the operator, not as a filter.

### E33b. VLM review with collages, on Colab, 2026-10-23
- **Run:** `queue_review.py --collage`, then `experiments/vlm/run_queue_review_colab.sh` (Qwen3-VL-8B, full precision, L4).
- **Results** (`queue_review_results.md`, Collage views):
  - One collage image makes the model call almost everything "passing": real items kept 1–4 of 12 vs 6 with separate
    images.
  - It reads the grid as motion; the smaller tiles lose detail (debris kept 9–13 of 24 vs 21).
  - Separate images stay better.

### E34. Pooling the V-JEPA zone patches, 2026-10-19
- **Run:** `experiments/vjepa_normal/pooling.py` (v4 labels, leave-one-recording-out).
- **Compared:** mean / median / max / mean+max / median+max over the zone; only the zone patches under YOLO vehicle boxes
  (whole box, or bottom quarter); zone + box.
- **Results** (`pooling_results.md`):
  - Median = mean (the vectors correlate at 0.997).
  - Box-only pooling: best danger-vs-safe AUC (0.967 vs 0.958) but a worse CHECK queue (+11 at 9.8/h vs +14 at 6.9/h).
  - No pooling separates "on the tracks" from "too close" (0.71–0.74).
  - Zone + box with logistic regression adds the most events (+16, recall 0.96) at 14.1 items/h.

### E35. Wheels as the footprint, 2026-10-19
- **Run:** `experiments/railwayvids/geometry/fix4_wheels.py --prepare`, then Grounding DINO base on a Colab T4
  (`--colab`, or the steps by hand), then `--score`.
- **Results** (`fix4_results.md`):
  - Wheels found on 94% of the 1,362 stops.
  - As the footprint: on-track recall 0.58, merged 0.77 (E8 box: 0.73 / 0.90).
  - Visible wheels are the near-side ones, so they mark only the camera-side edge of the footprint.
  - Wheels or box: on-track 0.75 at 4.0/h.

### E36. Camera geometry from the scene and 3D boxes, 2026-10-19 / 20
- **Run:** `vanishing.py` → `calibrate.py` (rails + panel joints) → `calibrate_cars.py` (height check) → `fix5_box3d.py`,
  all in `experiments/railwayvids/geometry/`.
- **Results** (`vanishing_results.md`, `fix5_results.md`):
  - Calibration without measurements: focal length consistent per setup; camera height 2.0–2.7 m from the rail gauge.
  - 3D-box footprint: merged 0.86 alone, 0.90–0.91 with "or box"; on-track 0.61 / 0.74.
  - It does not beat the E8 box, and is sensitive to the calibration.

### E37. A wheel detector trained on Open Images, 2026-10-20
- **Run:** `experiments/wheel_detector/run_colab.sh` (Colab L4; restarts from the last checkpoint if the VM is reclaimed),
  then `fix4_wheels.py --score --dets detections_yolo.json --tag _yolo --thrs 0.25,0.4,0.55`.
- **Results** (`railwayvids/geometry/fix4_results_yolo.md`):
  - YOLO11s, 12,000 Open Images pictures: mAP50 0.69 on Open Images validation.
  - 48 ms per crop on the Mac CPU (Grounding DINO about 9 s).
  - As the footprint, the same as Grounding DINO (merged 0.78 alone, 0.90 with the box).

### E38. Optical-flow stillness, 2026-10-23
- **Run:** `experiments/railwayvids/geometry/flow_stillness.py` (`--video`, `--pairs`, `--flow farneback|farneback_short`
  on the Mac; RAFT via `run_flow_colab.sh` on a Colab L4), then `--score`.
- **Results** (`flow_results.md`): flow does not beat E8's box-overlap check.
  - Flow alone: RAFT 0.86 at 24 false alarms/h.
  - E8 or flow: 0.94 at 15–27/h.
  - E8 and flow: 0.86 at 1.6/h (RAFT).
  - Farneback misses the motion of smooth car bodies.

### E39. The hand-drawn zones as the Track 1 baseline, 2026-10-23
- **Run:** `experiments/railwayvids/geometry/e8_drawn.py`; follow-ups re-scored with `rescore_drawn.sh`.
  The zone switch lives in `evaluate_policies.py`: `RCS_ZONES=drawn`, `RCS_CLOSE=area`, `RCS_AREA_THR=0.10`.
- **Results** (`e8_drawn_results.md`):
  - E8 had used an older band over the rails.
  - With the drawn rail zone and "too close = >= 10% of the footprint in a too-close area": 0.91 recall at 3.2/h,
    now the baseline. It was picked after seeing both crossings, because the cross-site choice was unstable.
  - Follow-ups (`*_drawn.md`) keep their conclusions.

### E40. Optical flow as a CHECK-queue filter, 2026-10-23
- **Run:** `experiments/deployment_tests/queue_flow.py`.
- **Results** (`queue_flow_results.md`): the filter drops items where everything in the area moves.
  - Items: 5.3 -> 4.2 per hour.
  - It loses 1 real event, so it is not used as a filter.

### E41. The best pipeline end to end, 2026-10-23
- **Run:** `pipelines/best/run.py` (`analyse`, `memory`, `score`, `describe`).
  - Evaluation: `experiments/best_pipeline/colab_eval.py` (Colab A100), then `evaluate.py --evaluate`.
- **Results** (`experiments/best_pipeline/results.md`):
  - YOLO11m + drawn zones: Track 1 0.92 at 3.7/h; HIGH alarms 98% correct; with the kNN CHECK queue 0.93 at 4.2
    items/h.
  - Track 2: 99% of occupied time, 0.6 false minutes/h.
  - A100: about 1.5 min per 10 min of video.
  - VLM as a filter drops 3 of the 4 queue events: description only.

### E42. Error analysis of the best pipeline, and mitigations, 2026-10-27
- **Run (all in `experiments/best_pipeline/`):** `render.py` (annotated videos + review page), `error_analysis.py`,
  `fixes.py`, `mitigations.py --cache`, then `mitigations.py`.
- **Results** (`error_analysis.md`, `fixes_results.md`, `mitigations_results.md`):
  - False alarms (14):
    - 7 are cut-off cars in the bicentennial near-corner, whose too-close area runs to the image corner;
    - 4 are 'stops' stitched from different passing vehicles;
    - 3 are borderline cars waiting on the far side.
  - About 16 of the 25 unlabelled alarms look like real events.
  - Misses (23):
    - 5 are detections that come after a short clip ends;
    - 4 are slow vehicles on the rails;
    - 5 are short or flickering stops;
    - 4 are just under the 10% threshold on the far side;
    - 2 are storm shake, 2 are glare or no box.
  - Best mitigation: dwell-on-rails rule + 5% for far-side areas, 0.93 at 4.8/h (on-track 0.71).
  - Rejected: strict stillness, ignoring cut-off boxes, the appearance check, 2.5 / 4 s.
  - Labelling page for dataset v5 (`label_page.py`, `data/best_pipeline/label_v5/index.html`, local only): 103 cases
    (34 unlabelled alarms, 18 false alarms, 18 misses of pipeline v2; 33 alarm-worthy clips noted 'On another road'),
    one clip each with the zones and the alarm's box. `experiments/railwayvids/dataset/build_v5.py` turns the
    downloaded `v5_review_labels.json` into `railway_crossing_stops_v5` (tested on made-up answers).

### E43. Best pipeline v2: the E42 rules in the pipeline, 2026-10-27
- **Run:** `python -m pipelines.best.run track1 --zones Z --out-dir D` and `score` per recording (on the E41 runs), then
  `BEST_RESULTS=results_v2.md experiments/best_pipeline/evaluate.py --evaluate`; `render.py` re-renders the videos.
- **Results** (`experiments/best_pipeline/results_v2.md`):
  - Dwell rule + 5 % beyond the tracks are now the defaults (`--dwell-s 0 --far-share 0.10` = E41, checked).
  - Track 1 0.93 at 4.8/h (E41 0.92 at 3.7/h); on the tracks 0.71 (0.68); with the CHECK queue 0.95.

### E44. A re-identifying tracker for the stop rule, 2026-10-27
- **Run:** `experiments/best_pipeline/reid_tracker.py --track` (YOLO11m + BoT-SORT with ReID, Mac MPS), then `--score`.
- **Results** (`reid_tracker_results.md`): requiring one vehicle ID for >= 50 % of a stop's boxes cuts false alarms 4.8
  -> 3.7/h and removes 3 of the 4 stitched false alarms, but loses 7 real events (0.93 -> 0.91). Not adopted as a
  filter; possible use as a priority signal, or with a tracker tuned to keep IDs through occlusion.

### E45. Frame stabilisation against storm shake, 2026-10-27
- **Run:** `experiments/best_pipeline/stabilise.py` (occupancy monitor `FrameAligner`, frames registered to the empty view).
- **Results** (`stabilise_results.md`): the camera moves <= 5 px around the storm misses (median 0.6 px); stabilising
  changes nothing on calm recordings and loses 1 event in the storm. The storm misses are flickering boxes and short
  stops, not camera shake. Rejected.

## Datasets built
- **2026-10-02, 11:16: `railway_crossing_stops_v1`.** 281 segments.
  - Run: `python experiments/railwayvids/dataset/derive_labels.py && python experiments/railwayvids/dataset/build_dataset.py`.
- **2026-10-03, 21:45: `railway_crossing_stops_v2`.** 355 segments: v1 plus the 74 YOLO-only reviews.
  - The same commands, which now read both reviewer files: `reviewer_labels_v1.json` and `reviewer_labels_yolo_only_v1.json`.
- **2026-10-09: `railway_crossing_stops_v3`.** 519 segments: v2 + R. Gonzalez's labels + adjudication (E28). `build_v3.py`.
- **2026-10-15: `railway_crossing_stops_v4`.** 557 segments: v3 + 38 V-JEPA candidates (E30). `build_v4.py`. Current version.
- **v5 (pending labels):** v4 + the E42 review page answers (new segments at pipeline alarms, corrected labels, missed
  stops extended to when the vehicle leaves, 'On another road' clips settled). `build_v5.py --labels data/v5_review_labels.json`.
- **Track 2 labels:** `data/occupancy_gt/truth_v1.json` (every second of 3.8 h) and the 345-second test set (`deployment_tests/`).

## Next steps (as of 2026-10-19)
1. **Labels:** settle the ~22 "On another road" clips at the 10th corner; blind reviewer-agreement page; label the 139
   alerts of David's new pipeline (page ready).
2. **Check queue for the paper** (`docs/paper_notes/check_queue.md`): trigger on the classifier OR the clear-view
   distance; VLM review of queue items; honest recall on an exhaustively labelled recording.
3. **No site measurements:** keep unit-free rules; automatic zones need the UTCRS rail-segmentation weights.
4. **System:** YOLO11m + geometry with confidence levels; ResNet-18 or V-JEPA change detection for debris; speed on the
   target edge device.
5. **Data:** a third crossing; real debris footage.

## Appendix: test status at report time (2026-10-03)
- `cd occupancy_monitor && pytest -q`, run 2026-10-03 22:02–22:05: **33 passed** in 162 s (synthetic
  scenarios + unit tests + pipeline tests; `.venv` environment).
- Pipeline validation, 2026-10-03, on `10th_DSCF0270`:
  - `pipelines.vjepa_only` reproduces the E5 scan candidates exactly (10/10).
  - Given the same detections, `pipelines.yolo_only` reproduces the E8 alarms exactly (5/5).
  - With fresh detections under torch 2.14 / opencv 5.0 it finds 4 alarms: detector output differs slightly across library versions.
- The scoring scripts were re-run on 2026-10-03 and reproduce the E5 and E8 tables above
  (`candidate_score_results.txt`, `yolo_only_final_results.txt`).
