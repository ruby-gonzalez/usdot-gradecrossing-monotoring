# Experiments and the scripts that run them

One short entry per experiment, in the order they were done: what it tested, what it found, which scripts ran it,
and where its results are. Each script's docstring gives its exact settings and outputs; full details of E1–E12 are in
[`../EXPERIMENTS.md`](../EXPERIMENTS.md).

**Two tasks:**
- **Track 1:** a vehicle **stopped** on, or too close to, the tracks for more than 3 s.
- **Track 2:** **anything** in the crossing area (rail zone + too-close areas) for 3 s or more, moving or not; gaps of
  up to 2 s still count.

All zones are drawn by hand. Labels: Track 1 datasets v2 → v3 → v4 (v4 current); Track 2 per-second truth.

Run every command from the repository root. `data/` (videos, datasets, caches) is not in git; see the end of this file.

| Environment | Used for |
|---|---|
| `.venv` | occupancy monitor, dataset builders, packaging review pages |
| `.venv-vjepa` | almost everything else (torch, transformers, ultralytics, scikit-learn) |
| `.venv-vlm` | vision-language model runs (mlx-vlm, Qwen3-VL-8B 4-bit) |
| `../gaels_branch/.venv` + real bgslibrary | Gael's pipeline (E13); see [`gael_eval/BUILD_BGSLIBRARY.md`](gael_eval/BUILD_BGSLIBRARY.md) |

Model weights go in `weights/` (not in git; Ultralytics downloads them on first use).

---

## E1–E2. A classical occupancy monitor
- **What:** compare each frame with an empty-crossing reference cell by cell, with light-invariant tests, timers per cell
  and a moving-or-not check. Tested on synthetic scenes and on the 8 team clips.
- **Found:** a stopped car is never absorbed into the background, unlike adaptive background subtraction.
- **Scripts:** `occupancy_monitor/benchmarks/absorption_demo.py`, `occupancy_monitor/benchmarks/run_benchmark.py`; tests
  with `cd occupancy_monitor && pytest`.
- **Results:** `occupancy_monitor/RESULTS.md`.

## E3. V-JEPA 2 features on the team clips — `vjepa_team_clips/`
- **What:** can frozen V-JEPA 2 features separate normal / gates down / train / stopped?
- **Found:** trains clearly; stopped vehicles couldn't be tested (one clip); the features cluster by camera first.
- **Scripts:** `vjepa_features.py` → `vjepa_analysis.py`; `vjepa_latency.py` for speed.
- **Results:** `VJEPA_FINDINGS.md`, `vjepa_map.png`, `vjepa_distance.png`.

## E4. V-JEPA vs pixels vs occupancy monitor on the 46 original clips — `railwayvids/`
- **What:** a per-camera reference and "different for 3 s" persistence, on clean clips.
- **Found:** V-JEPA persistence AUC 0.99; occupancy monitor 0.76.
- **Scripts:** `match_clips.py` → `make_refs.py` → `make_zones.py` → `vjepa_extract.py` → `occupancy_eval.py` → `vjepa_eval.py`.
- **Results:** `vjepa_eval_results.txt`, `FINDINGS.md`.

## E5. Continuous V-JEPA scan and human review — `railwayvids/`
- **What:** scan all 3.8 h and send candidate moments to a review page.
- **Found:** 272 candidates. It finds stopped vehicles but can't tell "on the rail" from "just before it" (24% on-track).
- **Scripts:** `vjepa_scan.py` → `make_review.py --threshold 0.25` → `candidate_score_analysis.py`.
- **Results:** `candidate_score_results.txt`.

## Dataset v2 — `railwayvids/dataset/`
- **What:** 355 labelled clips: V-JEPA candidates + YOLO alarms + the original clips; sub-labels derived from reviewer notes.
- **Scripts:** `derive_labels.py` → `build_dataset.py`.
- **Results:** `DATASET_README.md` (becomes the dataset's README).

## E6–E7. Alarm policies, YOLO geometry, learned classifiers, improvements — `railwayvids/geometry/`
- **What:** YOLO11n finds vehicles; the footprint is checked against the rail band; standing still for 3 s. Also tried:
  learned classifiers, stabilisation, a bigger detector, high-res V-JEPA.
- **Found:** the merged policy (on the tracks OR too close) gives F1 0.94. Extra compute didn't help.
- **Scripts:** `detect_segments.py` → `evaluate_policies.py`; `vjepa_tiles.py`; `compare_detectors.py`.
- **Results:** `policy_results*.txt`, `detector_comparison.txt`, `FINDINGS.md`.

## E8. YOLO only vs V-JEPA + YOLO on all 3.8 h — `railwayvids/geometry/`, `../pipelines/`
- **What:** the full continuous comparison.
- **Found:** YOLO + geometry catches 93% at 5.3 false alarms/h; a V-JEPA gate gives 84% at 1.3.
- **Scripts:** `yolo_continuous.py` → `yolo_only_eval.py --review` → `yolo_only_final.py`; runnable versions in
  `../pipelines/` (`python -m pipelines.yolo_only.run ...`).
- **Results:** `yolo_only_final_results.txt`, `../pipelines/README.md`.

## E9–E12. Vision-language model as the judge — `vlm/`
- **What:** Qwen3-VL-8B zero-shot (raw frames, zone shaded), prompt variants, as a checker of YOLO alarms, and LoRA
  fine-tuning.
- **Found:** never better than always saying ALARM; its answer follows the wording, not the picture.
- **Scripts:** `run_vlm.py` / `analyze_vlm.py`; `run_vlm_v2.py` / `analyze_vlm_v2.py`; `run_verifier.py` /
  `analyze_verifier.py`; `lora_cv.py` / `analyze_lora.py`.
- **Results:** `vlm_results_Qwen3-VL-8B-Instruct-4bit.md`, `vlm_prompt_variants_results.md`, `verifier_results.md`,
  `lora_results.md`.

## E13. Gael's pipeline — `gael_eval/`
- **What:** SuBSENSE background subtraction, blobs of 3,800–10,000 px, DeepSORT tracking, 1 s dwell. Run unchanged
  on 13 recordings.
- **Found:** catches 28% of alarm-worthy stops; the blob size limits lose most cars. It did alarm on the cardboard box.
- **Scripts:** `run_gael.py --recording R` (per recording; `--replay` re-runs the later stages) → `analyze_gael.py`.
- **Results:** `gael_results.md` (v2), `gael_results_v4.md` (v4).

## E14. Simpler "something changed" detectors in V-JEPA's place — `anomaly/`
- **What:** pixel difference, occupancy timers, dual background, SuBSENSE, hand-crafted features, ResNet-18, DINOv2,
  PatchCore, PaDiM. Same windows, normal view and gate as V-JEPA.
- **Found:** ResNet-18 does as well as V-JEPA (AUC 0.88 vs 0.69) at about 1/20 of the compute.
- **Scripts:** `extract.py` → `deep.py --backbone resnet18` / `--backbone dinov2` → `evaluate.py --methods ... --tag all_methods`.
- **Results:** `results_all_methods.md` (v2), `results_all_methods_v4.md` (v4), `results_subset13.md` (with SuBSENSE).

## E15. Error audit of YOLO + geometry — `railwayvids/geometry/`
- **What:** sort every E8 error by the stage that failed, and check each one by eye.
- **Found:** YOLO caused only 5 of 57 errors; the geometry and zones cause the rest.
- **Scripts:** `error_audit.py`.
- **Results:** `error_audit.md`; `error_audit_cases.json` holds the hand-checked categories, which the fix scripts read.

## E16–E19. Geometry fixes, one by one and combined — `railwayvids/geometry/`, `railwayvids/zone_tool/`
- **What:**
  - Fix 1: a better footprint (masks, or the cut-off-box rule).
  - Fix 2: zones redrawn by hand, with too-close areas (drawn with `zone_tool/template.html`).
  - Fix 3: a stricter standing-still test.
  - Fixes 1+2 combined.
- **Found:** on-track recall 0.75 → 0.84 with fixes 1+2 (in-sample). Fix 3 rejected: it misses cars creeping onto the rails.
- **Scripts:** `fix1_footprint.py`, `fix2_zones.py`, `fix3_still.py`, `fix12_combo.py`.
- **Results:** `fix1_results.md`, `fix2_results.md`, `fix3_results.md`, `fix12_results.md` (+ `_v4` versions).

## Flagged but unlabelled moments — `railwayvids/dataset/`
- **What:** every detector alarm that no clip covered, put on review pages for a second reviewer, plus a portable zip.
- **Scripts:** `find_unlabelled.py` → `make_unlabelled_review.py` → `package_review.py [--set e30|david]`.

## E20. David's first pipeline, 4 ways to hold the alarm — `david_v1/`
- **What:** YOLO + ByteTrack dwell, MOG2 debris, and his safety latch vs 3 other hold rules, on 4 excerpts.
- **Found:** the latch catches everything but alarms on most safe clips; no rule beats YOLO + geometry.
- **Scripts:** `run_david.py --recording R --start A --end B` → `score_excerpts.py`.
- **Results:** `excerpt_results.md` (v2), `excerpt_results_v4.md` (v4).

## E21–E23. VLM: richer inputs, free descriptions, debris and weather — `vlm/`
- **What:** boxes, coordinates, crops and our measurements in the prompt; free scene descriptions with a danger score;
  naming debris and describing weather and time of day.
- **Found:**
  - Best F1 0.79, only with our own measurements (which alone score 0.88).
  - Danger scores don't separate the classes.
  - It names debris well when pointed at it (change-detector boxes, or the empty view).
  - Weather and time are reliable.
- **Scripts:** `run_vlm_v3.py` / `analyze_vlm_v3.py`; `run_vlm_describe.py`; `run_vlm_debris.py`.
- **Results:** `vlm_richer_inputs_results.md`, `describe_pilot.md`, `debris_results.md`.

## E24–E27. Track 2: is anything in the crossing? — `occupancy/`
- **What, step by step:**
  - Label 600 seconds by hand (`make_gt_page.py`) and score first methods (`eval_occupancy.py`).
  - Compare 11 segmentation models (`seg_models.py`).
  - Make an automatic truth for all 3.8 h from two models (`auto_gt.py`); review every disagreement plus an audit by
    hand (`make_review_page.py`).
  - Score every method on all 3.8 h (`eval_full.py`).
- **Found:**
  - YOLO11s-seg and SegFormer are best.
  - The automatic truth is 1.7% wrong on the audit.
  - YOLO box bottoms cover 97% of the occupied time at 0.7 false minutes per hour; night 87%.
- **Results:** `occupancy_results.md`, `seg_models_results.md`, `occupancy_full_results.md`.

## E28. Dataset v3: a second reviewer and settling disagreements — `railwayvids/dataset/`, `railwayvids/geometry/`
- **What:** R. Gonzalez's labels (6 unsure, 59 "near, no note", 164 new moments); a side-by-side page for disputed
  clips; a written "too close" rule.
- **Found:** with consistent labels, false alarms are 2.1 per hour, not 5.3.
- **Scripts:** `build_v3.py`, `make_relabel_page.py`, `score_v3.py`.
- **Results:** `score_v3_results.md`.

## E29. V-JEPA / ResNet-18 compared with a labelled normal view — `vjepa_normal/`
- **What:** features for every second; "normal" = clear seconds of other recordings, or a bank of clear + traffic
  seconds; and a classifier trained on labelled seconds.
- **Found:** danger vs normal traffic AUC 0.67 → 0.87; the classifier reaches 0.96. Still too imprecise as an alarm on
  its own.
- **Scripts:** `extract.py` (about 75 min) → `analyze.py`.
- **Results:** `e29_results.md`.

## E30. As a gate on YOLO alarms, and as a finder of new events; dataset v4 — `vjepa_normal/`, `railwayvids/dataset/`
- **Found:**
  - As a gate: false alarms 2.1 → 0–1 per hour, but recall drops 0.90 → 0.84–0.86.
  - Discovery: 38 new moments, 27 real, 7 of them missed by YOLO. These became dataset v4.
- **Scripts:** `scores.py` → `gate_discover.py` (add `--gate-only` with `RCS_DATASET=railway_crossing_stops_v4` for v4)
  → `build_v4.py`.
- **Results:** `e30_results.md` (v3), `e30_results_v4.md` (v4).

## Tier 1: checks on v4 — `v4_checks/`
- **What, by script:**
  - `heldout.py`: settings chosen without the test data.
  - `learned_v4.py`: learned classifier.
  - `e14_e29_v4.py`: E14 table with the E29 scores.
  - `agreement_page.py`: blind second labels for reviewer agreement.
  - Older scripts re-scored on v4 (see below).
- **Found:**
  - The merged result holds held-out (0.90 at 2.1/h).
  - The on-track gains of the fixes mostly don't.
  - The learned classifier beats the rule on-track (recall 0.84 vs 0.73).
  - Most misses are vehicles at the stop line.
- **Results:** `README.md` (summary), `heldout_results.md`, `learned_v4_results.md`, `e14_e29_v4_results.md`.

## Tier 2: tests for a deployable system — `deployment_tests/`
- **What, by script:**
  - `live_reference.py`: normal view with no labels.
  - `confidence_levels.py`: model agreement as confidence levels.
  - `track2_hold.py`: holding the Track 2 alert.
  - `night.py`: detector size and glare at night.
  - `debris_paste.py`: pasted debris.
  - `track2_testset_page.py` → `track2_testset_score.py`: fresh hand-labelled Track 2 test set.
- **Found:**
  - A rolling YOLO-empty normal view matches the labelled one.
  - HIGH-confidence alarms are 99% right, and a V-JEPA check queue lifts recall 0.90 → 0.95.
  - No alert hold is needed.
  - YOLO11m fixes night (98%).
  - V-JEPA / ResNet find 92% / 90% of pasted debris; detectors 15–17%.
  - The automatic truth is 99% right.
- **Results:** `README.md` (summary) and one `*_results.md` per script.

## E31. David's new pipeline — `david_v2/`
- **What:** his rewritten pipeline (repo `gradecrossing-monitoring-cv`, commit 2ee9872, default settings) on all 23
  recordings, with the rail zone and with rail + too-close areas, scored on both tracks.
- **Found:**
  - Track 1 recall 0.90 at 35 false alarms/h (YOLO + geometry 0.90 at 2.1). It catches 26 events ours misses.
  - Track 2: 74% of occupied time (ours 97%).
- **Scripts:** `run_david_v2.py --recording R --zone rail|area` → `score_david_v2.py`; `make_review_page.py` for its
  139 alerts at unlabelled moments.
- **Results:** `david_v2_results.md`.

## E32. Which classifier on V-JEPA / ResNet features — `vjepa_normal/`
- **What:** the E29 task (danger vs safe, per second, v4 labels, leave-one-recording-out) with eight classifiers: logistic
  regression, linear SVM, k-nearest neighbours, random forest, gradient boosting, MLP, logistic regression on 3 s of
  context, and an attentive probe over every area patch. Scored per second, as a 3-s alarm, and as the CHECK queue.
- **Found:**
  - The classifier changes AUC little (0.94–0.97).
  - The attentive probe is the best standalone alarm (7–8 false/h), but it adds few events beyond YOLO.
  - k-nearest neighbours makes the best CHECK queue (+13 events at 11.9 items/h, 36% real).
  - Training on one crossing and testing on the other hurts every classifier.
- **Scripts:** `classifiers.py` (runs V-JEPA and ResNet in separate processes; uses the `scores/` cache for the
  clear-view distance).
- **Results:** `classifiers_results.md`.
- **Follow-up:** `deployment_tests/check_queue_models.py` puts kNN into the confidence-level pipeline. It needs half the
  CHECK items for the same events (k=50, threshold 0.6), only with memory from the same camera setup.
  Results in `deployment_tests/check_queue_models_results.md`.

## E33. A local VLM reviewing the CHECK queue — `vlm/`
- **What:** Qwen3-VL-8B and -4B on every CHECK item and on pasted debris: the empty crossing + 3 frames with the zones
  outlined; describe, then pick a category; A, B and E stay in the queue.
- **Found:** as a filter it loses 4–5 of the 14 added events; it misjudges zone boundaries and cut-off cars. It is useful
  as a description for the operator, not as a filter.
- **Scripts:** `queue_review.py --prepare | --run 8B | --run 4B | --score`; collages: `--collage`, then
  `run_queue_review_colab.sh` (Colab L4, full-precision Qwen3-VL-8B; worker `queue_review_colab.py`).
- **Collage follow-up (E33b):** one grid image instead of separate pictures makes the model call almost everything
  "passing" (real items kept 1–4 of 12 vs 6); separate images stay better.
- **Results:** `queue_review_results.md`.

## E34. Pooling the V-JEPA zone patches — `vjepa_normal/`
- **What:** mean, median, max and combinations over the zone; only the patches under YOLO vehicle boxes or their bottom
  quarter; zone + box. Same task and scoring as E32.
- **Found:**
  - Median = mean.
  - Box-only pooling gives the best AUC but a worse CHECK queue.
  - No pooling separates on-track from too-close.
  - Zone + box adds the most events (+16).
- **Scripts:** `pooling.py`.
- **Results:** `pooling_results.md`.

## E35. Wheels as the footprint — `railwayvids/geometry/`
- **What:** Grounding DINO (zero-shot, "wheel. tire.") on 3 crops of each of the 1,362 YOLO stops near the zone, run on
  a Colab T4. The bottom of each wheel replaces the box's bottom quarter as the footprint; scored as E16.
- **Found:**
  - Wheels are found on 94% of stops.
  - Alone they are worse (merged recall 0.77 vs 0.90): only the near-side wheels are visible, so they mark the
    camera-side edge of the footprint, not all of it.
  - Wheels or box: +3 on-track events.
- **Scripts:** `fix4_wheels.py --prepare | --colab | --score`.
- **Results:** `fix4_results.md`.

## E36. Camera geometry from the scene, and 3D boxes — `railwayvids/geometry/`
- **What:** each camera calibrated from the crossing itself: rails and panel joints give the horizon and focal length,
  the rail gauge the camera height (cross-checked with car sizes). Then a vehicle-sized 3D box is fitted to every stop
  (YOLO box + wheels), and its floor is used as the footprint.
- **Found:**
  - The calibration works (top-down views correct; focal length consistent).
  - The 3D-box footprint does not beat the E8 box and is sensitive to the calibration.
- **Scripts:** `vanishing.py` → `calibrate.py` → `calibrate_cars.py` → `fix5_box3d.py`; `bev_check.py` for a top-down
  view.
- **Results:** `vanishing_results.md`, `fix5_results.md`, `data/geometry/calibration_cars.md`.

## E37. A wheel detector trained on Open Images — `wheel_detector/`
- **What:** YOLO11s fine-tuned on 12,000 Open Images V7 pictures with "Wheel" / "Tire" boxes, on a Colab GPU, then
  used as the E35 wheel detector.
- **Found:**
  - mAP50 0.69 on Open Images validation.
  - About 190x faster than Grounding DINO.
  - Finds the wheels well on our footage.
  - The Track 1 result is the same as with Grounding DINO: the footprint idea is the limit.
- **Scripts:** `train_wheels_colab.py` (runs on the Colab VM), `run_colab.sh` (driver: upload, train, poll, download,
  resume); scoring with `railwayvids/geometry/fix4_wheels.py --dets detections_yolo.json --tag _yolo`.
- **Results:** `railwayvids/geometry/fix4_results_yolo.md`; weights `weights/yolo11s_wheels_oi.pt` (not in git).

## E38. Optical flow for "standing still" — `railwayvids/geometry/`
- **What:** dense flow (Farneback on the Mac, RAFT on Colab) inside each YOLO box, camera shake removed; stillness
  from flow instead of / next to E8's box-overlap check.
- **Found:**
  - Not better.
    - Flow alone: 0.86 at 24/h.
    - E8 or flow: 0.94 at 15–27/h.
    - E8 and flow: 0.86 at 1.6/h.
  - Farneback misses the motion of smooth car bodies.
- **Scripts:** `flow_stillness.py --video | --pairs | --flow farneback|farneback_short | --score`;
  `run_flow_colab.sh` (RAFT).
- **Results:** `flow_results.md`.

## E39. The hand-drawn zones as the baseline — `railwayvids/geometry/`
- **What:** E8 on the hand-drawn rail zone + too-close areas, with several too-close rules; every footprint follow-up
  re-scored on it.
- **Found:**
  - Rail zone + ">= 10% in a too-close area": 0.91 at 3.2/h, the new baseline.
  - Follow-ups keep their conclusions.
- **Scripts:** `e8_drawn.py`, `rescore_drawn.sh` (zone switch in `evaluate_policies.py`).
- **Results:** `e8_drawn_results.md`, `*_drawn.md`.

## E40. Optical flow as a CHECK-queue filter — `deployment_tests/`
- **What:** drop review items where every vehicle in the area keeps moving (RAFT).
- **Found:** removes 1 item/h but loses a real event, so flow is used as information only.
- **Scripts:** `queue_flow.py`.
- **Results:** `queue_flow_results.md`.

## E41. The best pipeline end to end — `best_pipeline/` and `pipelines/best/`
- **What:** one runnable pipeline: YOLO11m + drawn zones (Track 1 and Track 2); V-JEPA kNN for HIGH/NORMAL and the
  CHECK queue; optional VLM description + flow fact. Run on all 23 recordings on a Colab A100.
- **Found:**
  - Track 1: 0.92 at 3.7/h; 0.93 with the queue.
  - Track 2: 99% of occupied time.
  - About 1.5 min per 10 min of video.
- **Scripts:** `pipelines/best/run.py`; `colab_eval.py` (driver), `evaluate.py`.
- **Results:** `results.md`.

## E42. Error analysis of the best pipeline, mitigations, labelling page for v5 — `best_pipeline/`
- **What:** every false alarm, unlabelled alarm and miss of E41, diagnosed automatically and checked on drawn frames;
  candidate fixes and mitigations tested on the same detections; a labelling page for the disagreements.
- **Found:** labels and zone definitions cause most errors; dwell-on-rails + 5 % beyond the tracks is the best rule change.
- **Scripts:** `render.py` (annotated videos + index), `error_analysis.py`, `fixes.py`, `mitigations.py`, `label_page.py`
  (+ `label_page_template.html`); `railwayvids/dataset/build_v5.py` (dataset v5 from the page's answers).
- **Results:** `error_analysis.md`, `fixes_results.md`, `mitigations_results.md`.

## E43. Best pipeline v2 — `best_pipeline/` and `pipelines/best/`
- **What:** the E42 rules in `pipelines/best/run.py` (new `track1` step, `--dwell-s`, `--far-share`).
- **Found:** Track 1 0.93 at 4.8/h, on the tracks 0.71; E41 reproduced exactly with the rules off.
- **Scripts:** `evaluate.py` with `BEST_RESULTS=results_v2.md`.
- **Results:** `results_v2.md`.

## E44. Re-identifying tracker for the stop rule — `best_pipeline/`
- **What:** YOLO11m + BoT-SORT with ReID; stops must belong to one vehicle ID.
- **Found:** fewer stitched false alarms (4.8 -> 3.7/h) but 7 real events lost; not adopted as a filter.
- **Scripts:** `reid_tracker.py` (`--track`, `--score`).
- **Results:** `reid_tracker_results.md`.

## E45. Frame stabilisation — `best_pipeline/`
- **What:** register frames to the empty view (occupancy monitor aligner) before the stop rule.
- **Found:** the camera barely moves even in the storm (<= 5 px); no gain. Rejected.
- **Scripts:** `stabilise.py`.
- **Results:** `stabilise_results.md`.

---

## Re-running older scripts on newer labels

E13–E20 scripts score on dataset v2 by default. To score on another version without overwriting the original results
(see [`dsconfig.py`](dsconfig.py)):

```bash
export RCS_DATASET=railway_crossing_stops_v4 RCS_TAG=_v4
.venv-vjepa/bin/python experiments/railwayvids/geometry/error_audit.py     # -> error_audit_cases_v4.json
.venv-vjepa/bin/python experiments/railwayvids/geometry/fix12_combo.py     # -> fix12_results_v4.md
.venv-vjepa/bin/python experiments/gael_eval/analyze_gael.py               # -> gael_results_v4.md
.venv-vjepa/bin/python experiments/anomaly/evaluate.py --methods vjepa pixel occupancy dualbg handcrafted resnet_cos dino_cos patchcore dino_patchcore padim --tag all_methods
```

`fix2_zones.py` is not re-run this way: it would re-estimate the zone transfer and rewrite `data/zones_v2/`.

## Data (not in git)

| Path | What |
|---|---|
| `data/railwayvids/{10th,bicentennial}/unclipped/*.MP4` | the 23 source recordings (project Drive) |
| `data/railway_crossing_stops_v2`, `_v3`, `_v4` | Track 1 datasets (clips, labels, README); v4 is current |
| `data/zones_v2/<recording>.json` | hand-drawn rail zone + too-close areas (1280×720) |
| `data/occupancy_gt/truth_v1.json` | Track 2 per-second truth for all 3.8 h; labelling pages; test set |
| `data/*.json` | raw labels from each review round |
| `data/railwayvids_work/` | caches: YOLO detections, V-JEPA scan, references, review pages |
| `data/vjepa_normal/` | E29 features (4.5 GB) and cached scores |
