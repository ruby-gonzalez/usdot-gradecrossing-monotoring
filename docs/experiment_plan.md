# Experiment plan and open issues

Last updated 2026-10-08. Two tracks are kept side by side:

- **Track 1, STOPPED vehicle** (E1–E21): a vehicle stops on, or too close to, the tracks for more than 3 s.
- **Track 2, crossing OCCUPIED** (from 2026-10-08): anything is in the rail zone or the too-close areas for ≥ 3 s, moving
  or stopped; gaps ≤ 2 s still count as continuous occupation.

Neither track replaces the other.

## Deployment issues to solve (from the Track 2 labelling, 2026-10-08)

1. **Headlight glare at night is segmented as objects.**
   - **What happens:** at night, light from headlights on the road surface inside the zones (and reflections on wet
     asphalt) is picked up by segmentation models as objects.
   - **Evidence:**
     - In the verification review, YOLO11s-seg called the area occupied while it was clear on **89 night seconds**;
       SegFormer-ADE20k did so on 15.
     - Bicentennial night recordings had the most disagreement between the two models (8–13% of seconds).
   - **Ideas to test:**
     - require the object to have a vehicle-like shape or size;
     - ignore mask regions that are saturated or very bright and thin (light beams);
     - check consistency over 2–3 frames (glare moves with the car that casts it);
     - use the infrared camera's night mode properly (exposure);
     - combine with the class-agnostic change detectors only where a detector agrees;
     - fine-tune a segmentation model with night glare examples as negatives.
   - **How to evaluate:** the night seconds of the verified Track 2 ground truth (`data/occupancy_gt/`), looking at the
     share of clear night seconds flagged.
2. **Several models and their agreement in the real system.**
   - **Idea:** run more than one model, e.g. YOLO11s-seg + SegFormer, plus a class-agnostic change detector for unknown
     objects. Use **agreement as a confidence measure**:
     - both say occupied: alert;
     - they disagree: lower-confidence alert, log it, and keep the clip for review;
     - only the change detector fires: possible unknown object.
   - **Evidence so far:**
     - where YOLO11s-seg and SegFormer agree, they were wrong on only 1.7% of audited seconds (5 of 299;
       95% CI 0.7–3.9%);
     - disagreements are where most errors sit (SegFormer was right on 195 of 282, YOLO on 87).
   - **To do later (real system):**
     - decide the fusion rule (AND / OR / weighted);
     - measure the compute budget on the target edge device;
     - measure alert quality per rule on the verified ground truth.

## Deferred experiments (decided to hold, not dropped)

| Experiment | Track | Status / notes |
|---|---|---|
| RT-DETR vs YOLO detectors (RT-DETR-L, YOLO11l for a fair size comparison) in the E8 pipeline | 1 | on hold; audit (E15) says the detector causes few errors |
| More simple anomaly detectors (per-patch z-score, PCA/eigenbackground, Isolation Forest / one-class SVM on ResNet features, optical-flow stationarity) | 1, 2 | on hold |
| i-ASAP ideas (pretrained background-reference CNN, weak labels from SuBSENSE, RC-SAFE-like network with a fixed reference, debris test) | 2 (unknown objects) | see `docs/ideas_from_iasap.md` |
| Pasted-in debris (boxes, cones, tyres, pallet; day / night) to measure unknown-object detection | 2 | needed: no labelled debris set; segmentation models missed the small storm debris (c077) |
| Fix 1 on the ground plane (homography, judge "on the rails" / "too close" in metres) | 1 | next geometry step after fixes 1 + 2 (E19) |
| Trim the 10th too-close area near the cross-road stop line, re-score fix 2 | 1, 2 | the corner caused 8 false alarms in E17 |
| Honest check of fixes 1 + 2: choose settings on some recordings, test on others / new recordings | 1 | settings were chosen on the same 3.8 h |
| David's pipeline on all 23 recordings (rules B and C) | 1, 2 | excerpts done (E20) |
| Gael's pipeline on the remaining 10 bicentennial recordings and its tuning re-run (wider blob limits, footprint, 3-s dwell) | 1, 2 | 13 of 23 done (E13) |
| Larger VLM (e.g. Qwen3-VL-32B) on the lab GPU | 1 | 8B failed in all roles (E9–E12, E21, E22) |
| Labels: near_unspecified relabel (59 clips) and the 164 newly flagged moments | 1 | done 2026-10-09: `data/railway_crossing_stops_v3` (v2 + Ruby + adjudication of 83 rows); Track 1 re-scored in `experiments/railwayvids/geometry/score_v3_results.md`. Next: re-run the drawn too-close areas (fix 2b) on v3, they now give more false alarms than the distance rule |
| Gate-state handling | 1, 2 | out of scope for now |
| Redo the V-JEPA "normal" reference with labelled normal seconds (E29) | 1, 2 | done 2026-10-09: `experiments/vjepa_normal/e29_results.md`. Labelled normal fixes V-JEPA (danger vs traffic AUC 0.67 -> 0.87 with a clear + traffic bank); a classifier on V-JEPA features reaches 0.96 AUC, but as a stand-alone Track 1 alarm it still gives ~10-15 false alarms/h vs 2.1 for YOLO + geometry. ResNet-18 is as good. Next: use it as a gate or for Track 2 / unknown objects; check label noise inside segments |
