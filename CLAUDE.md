# CLAUDE.md

Guidance for Claude Code when working in this repository.

## Project

Grade-crossing monitoring: a **classical-CV pipeline** that watches railroad
grade crossings and raises an alarm when an object stalls/loiters on the track
corridor. Branch: `gaels_branch`. Rail segmentation code (`infer_seg_lines.py`,
`train_rail_seg.py`) was provided by UTCRS @ UTRGV.

Most active work lives in [bgs_playground/](bgs_playground/).

**Current goal:** IEEE paper draft comparing BGS/blob, optical flow, and YOLO
on the v4 dataset. Paper lives at
[bgs_playground/final_paper_tests_using_v4_labels/paper/innova_railpaper.tex](bgs_playground/final_paper_tests_using_v4_labels/paper/innova_railpaper.tex).

---

## Blob/BGS Pipeline

Implemented in [bgs_playground/new_pipeline.py](bgs_playground/new_pipeline.py),
`annotate_full_video()`:

1. **Background subtraction** — `SuBSENSE().apply(frame)` → foreground mask
2. **Blob detection** — `detect_blobs()` in
   [blob_analysis.py](bgs_playground/blob_analysis.py): morphological clean →
   `connectedComponentsWithStats` → size-filtered blob list.
3. **Gate filter** — disabled (`min_gate_aspect=0`) in all paper experiments.
4. **Tracking** — blobs → DeepSORT (`deep_sort_realtime`) → confirmed tracks.
5. **ROI** — manual `--zone-json`. LK stabilization available via
   [Stabilization.py](bgs_playground/Stabilization.py) but was tested (E45)
   and rejected — no gain.
6. **Alarm** — per-track dwell counter. `dwell >= dwell_frames` → `ALARM`.

### Parameters used in paper experiments

| Parameter | Value | Note |
|---|---|---|
| `dwell_frames` | 90 | |
| `min_area` | 3800 px² | **Known issue — see below** |
| `max_area` | 10,000 px² | **Known issue — see below** |
| `n_init` | 3 | DeepSORT confirmation frames |
| `max_age` | 30 | DeepSORT track survival |
| `max_cosine_distance` | 0.2 | DeepSORT appearance gate |
| `min_gate_aspect` | 0 | Gate filter disabled |
| `stabilize_roi` | False | |

### CRITICAL: max_area issue on full v4 videos

At 1280×720, `max_area=10000` is only ~1% of the frame — roughly 100×100 px.
A car at mid-frame is typically 150×80 px (~12,000 px²), already over the cap.
This means **most car-sized blobs are filtered before DeepSORT ever sees them**,
which is why the blob pipeline returned 0 alarm intervals on all 23 v4 recordings.
The 0-recall result also reflects genuine SuBSENSE object absorption, but the
area filter compounds the problem. Any re-run on full videos should use
`max_area` in the 60,000–100,000 px² range.

---

## Optical-Flow Stagnation Detector

Standalone prototype in [bgs_playground/optflow_prototype.py](bgs_playground/optflow_prototype.py).
Pure OpenCV, no `pybgs`/`torch`/`deep_sort`.

```
stagnant(x,y) = (|Sobel(x,y)| > tau_edge)   # textured
             AND (|flow(x,y)| < eps_v)        # motionless
             AND (x,y) in ROI
```

Dense Farnebäck flow. IoU-based dwell tracks. Morphological close fills hollow
outlines.

### Parameters used in paper experiments

| Parameter | Value |
|---|---|
| `dwell_frames` | 120 |
| `flow_eps` | 0.5 px/frame |
| `edge_thresh` | 35.0 |
| `close_kernel` | 5 |
| `open_kernel` | 0 |
| `iou_thresh` | 0.5 |
| `keep_alive_frames` | 15 |

### Zone files (expanded ROIs)

Scorers use these automatically:
- `data_set_v3/10th/reference/10th_zone_expanded.json`
- `data_set_v3/bicentennial/reference/bicentennial_zone_expanded.json`

---

## v4 Dataset and Scoring

### Dataset

- 23 full-length recordings (22 × 600 s + 1 × 365 s = 3.768 h total)
- Two sites: 10th Street (11 recordings), Bicentennial (12 recordings)
- 557 labeled segments: **275 ALARM / 282 CLEAR**
- Lives in: `bgs_playground/final_paper_tests_using_v4_labels/data_v4/`
- Labels CSV: `data_v4/segments - segments.csv`

### Scoring script

`bgs_playground/final_paper_tests_using_v4_labels/score_v4_unclipped.py`

Runs either pipeline on full unclipped videos end-to-end, scores each labeled
segment via overlap:
- **ALARM**: TP if any alarm interval overlaps `[event_start_s, event_end_s]`
- **CLEAR**: FP if any alarm interval overlaps `[event_start_s, event_end_s]`
- Segments scored independently.

```bash
python score_v4_unclipped.py --pipeline optflow --workers 4 --dwell-frames 120 \
  --tolerance 0 --output-dir results_tol0 --annotate
python score_v4_unclipped.py --pipeline blob --workers 2 \
  --tolerance 0 --output-dir results_tol0 --annotate
```

### Results (tolerance = 0, in results_tol0/)

| Method | TP | TN | FP | FN | Recall | FA/h |
|---|---|---|---|---|---|---|
| BGS + DeepSORT (dwell=90) | 0 | 282 | 0 | 275 | 0.00% | 0.0 |
| Optical flow (dwell=120) | 223 | 118 | 164 | 52 | 81.09% | 43.5 |
| YOLO + geometry (E8, report) | — | — | — | — | 90.0% | 2.1 |
| YOLO11m box bottoms (Track 2) | — | — | — | — | 97–100% | 0.7 min/h† |

Annotated videos: `results_tol0/annotated_optflow/` (46 mp4s), `results_tol0/annotated_blob/` (46 mp4s).

---

## Paper

**File:** `bgs_playground/final_paper_tests_using_v4_labels/paper/innova_railpaper.tex`
**References:** `paper/refs.bib`
**Title:** *Evaluating Classical Computer Vision Approaches for Stagnant Object Detection at Railway Grade Crossings*

### Status

| Section | Status |
|---|---|
| Abstract | Blank — write last |
| Introduction + RQs | Done |
| Related Work | Done |
| Methodology (all 3 pipelines) | Done |
| BGS results (v4) | Done — 0% recall |
| Optical flow results (v4) | Done — 81.09% recall |
| YOLO results | Done — from report numbers |
| Cross-method comparison table | Done — unified recall + FA/h |
| Discussion RQ1, RQ2, RQ3 | Done |
| Conclusion | Done |

### RQ formulations (Chuprov feedback applied)

- **RQ1**: Considering the adaptive nature of BGS, is it effective and reliable enough for real-world stagnation detection?
- **RQ2**: Considering the motion-sensitivity of dense optical flow, is it effective and reliable enough to distinguish genuine stalled objects?
- **RQ3**: Considering its strong object detection capabilities, is a YOLO-based classifier + geometric rules effective and reliable enough for safety-critical deployment?

---

## Environment

- `pybgs` compiled `.so` at `/home/gaelmarquez/bgslibrary/build_py` — injected
  into `sys.path` by `new_pipeline.py`. Do not `pip install pybgs`.
- Venv: `.myvenv`. Deps in [bgs_playground/reqs.txt](bgs_playground/reqs.txt).

---

## Working with the user (preferences)

- **Do not write or edit code without an explicit request.** The user usually
  implements changes themselves and prefers to be guided (design, exact hook
  points, thresholds, review) rather than handed diffs — confirm which mode
  before editing. (Creating docs like this file on request is fine.)
