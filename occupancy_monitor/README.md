# Crossing occupancy monitor

Detects vehicles that **stop** on a grade crossing for longer than a set time,
and **any other physical object** left there, including objects of no known
class. It works on video in real time on a CPU.

This is a new implementation on the local branch `occupancy-monitor`. It
replaces the core of `bgs_playground/new_pipeline.py` (SuBSENSE → blobs →
DeepSORT → per-track frame counter) with the approach the literature review
recommended. It keeps compatibility with Gael's zone JSON (`track_corridor.json`
from `extract_roi.py`), so the rail-segmentation ROI step still plugs in.
Gate-state handling is **not** implemented yet (deliberately deferred).

## Why a different core

| Problem in the BGS + tracker pipeline | What this monitor does instead |
|---|---|
| Adaptive background subtraction **absorbs a stopped car** into the background. MOG2 does it within ~5 s, KNN ~8 s (`benchmarks/absorption_demo.py`), and then the alarm clears while the car is still there | Compares every frame with an **empty-crossing reference** that is only updated where the crossing is **clear**. A stopped object can never be learned. A 10-minute stop stays in ALARM (test `test_long_stop_is_not_absorbed`) |
| Dwell counted **per tracker ID**: ID switches, blob splits and merges reset it | Dwell counted **per zone cell** in seconds, with a grace period and "uncertain = pause". IDs don't matter |
| `max_area=10000` drops big objects; `min_area=3800` drops small ones | No size cap. The minimum is 2 cells of 16 px (a 30×24 px box on the tracks is caught) |
| Time counted in frames (30 frames = 1 s) | All thresholds are in **seconds**, independent of fps (test `test_threshold_is_in_seconds_not_frames`) |
| One foot point per object must fall in the zone | Any occupied cell of the zone counts, plus a safety margin around the rails |
| Shake only moves the ROI outline; BGS still sees a shaking frame | The **whole frame** is registered to the reference (reference-anchored LK + RANSAC) before comparison |
| Shadows, clouds and headlights trigger BGS | Illumination-invariant tests: NCC, **ratio roughness** of log(current/reference) and shading-invariant chromaticity |
| Moving traffic occupies the crossing continuously | **Stability gate** (the short-term half of dual-background methods): a cell only accrues dwell while its content is also still |

Research basis (full review in the conversation that produced this):
AI City Challenge stalled-vehicle winners (2020–21) and Porikli's dual
background for the reference-plus-stability idea. Pamuła & Pamuła (Sensors
2021) and RC-SAFE (TRR 2023) for class-agnostic zone occupancy. BSUV-Net 2.0
for empty/recent reference pairs. Volpe GCTD (FRA RR 22-04) for automatic ROIs.
ByteTrack and BoT-SORT for tracking.

## Pipeline

```text
frame ─ resize (640 px wide) ─ align to reference anchor (LK fwd/back + RANSAC, brightness-normalised)
      ├ YOLO + ByteTrack every 0.2 s (optional) ─ labels, trains, occluders, stationary-track path
      ├ cell change vs empty reference: ratio roughness + NCC + chroma + brightness → changed / clear / uncertain
      ├ stability gate: cell content vs 1 s ago → moving cells hold, don't accrue
      └ per-cell occupancy timers (s) → regions → events: WARNING (3 s) → ALARM (10 s) → ended
                                        └ selective reference update: clear, undetected, unalarmed cells only
```

**Statuses:** `INITIALIZING` (building a reference) · `CLEAR` · `WARNING` ·
`ALARM` · `TRAIN` (train detected in the zone: obstruction logic paused) ·
`DEGRADED` (the zone can't be seen: alignment lost, glare, or most cells hidden).
DEGRADED is reported rather than silently treated as clear.

**Two alarm paths:**
1. **Occupancy** (always on). Any object, known or unknown.
2. **Detector track in the zone** (with a detector). A vehicle, person or
   animal whose foot point has been continuously in the zone, moving or not,
   and whose cells differ from the reference. This covers a car manoeuvring on
   the crossing, and low-contrast vehicles whose cells flicker.

Both paths feed the same event, which carries `sources` and a `label`
(vehicle, person, animal or unknown).

**Occlusion.** A *detected* road user whose ground contact is nearer the camera
than the zone hides the zone in the image. Those cells are paused, not counted.
An unknown object in front of the zone can't be told apart from one on it in
2D, so it alarms; a false alarm is the safer error.

## Quick start

```bash
cd occupancy_monitor
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt            # + `pip install ultralytics` for the detector

# 1. A danger-zone polygon in source-video pixels. Either Gael's extract_roi.py output
#    (track_corridor.json), or hand-drawn (see zones/*.json).
# 2. Optional but recommended: a verified-EMPTY reference image per camera
python -m crossing_monitor make-reference --video cam.mp4 --zone zone.json --start 120 --duration 5 --out ref_day.png

# 3. Run
python -m crossing_monitor run --video cam.mp4 --zone zone.json --out-dir out/cam \
    --reference ref_day.png --reference ref_night.png --detector yolo11n.pt
#    no --reference: a temporal-median bootstrap over the first 8 s (--bootstrap-seconds)
#    --alarm-seconds / --warning-seconds / --config my.yaml / --display / --no-video

# 4. Score against ground truth
python -m crossing_monitor evaluate --runs-dir out --gt-dir ground_truth
```

Outputs in `--out-dir`:
- `events.jsonl`: every event transition (`event_start`, `alarm`, `event_end`) with label, dwell, box, sources, track IDs and end reason.
- `status.jsonl`: status changes.
- `summary.json`: fps, time spent in each status, and all events.
- `annotated.mp4`: occupied cells go yellow to red with dwell; purple cells are uncertain or hidden; the zone outline is drawn with and without margin; the status banner is at the top.

All parameters, with explanations, are in
[`crossing_monitor/config.py`](crossing_monitor/config.py). The defaults are
dumped to [`configs/default.yaml`](configs/default.yaml).

## Tests and benchmarks

```bash
pytest -q                           # 32 tests, ~3 min (pytest -m "not slow" skips the 10-minute stop)
python benchmarks/run_benchmark.py  # 8 team clips × 3 configs → outputs/benchmark/results.md
python benchmarks/absorption_demo.py --stop 180
```

The synthetic scenes (`crossing_monitor/synth.py`) have exact ground truth:
empty, pass-through, steady traffic, stopped car, 10-minute stop, small unknown
debris, lighting ramp and jump, cloud and pole shadows, and camera jitter.

Real clips: the 8 clips from `dataset-pipeline/data/manifests/videos.yaml`
(about 8 min in total). Zones are hand-drawn in `zones/`, and labels are in
`ground_truth/`. The gates-down periods are labelled, so false alarms caused
by lowered gate arms are counted separately.

## Results so far

[RESULTS.md](RESULTS.md) has the full tables. On the 8 team clips with the
detector, the SUV on the crossing (clip01) alarms 10.2 s after it enters. There
are 13 false alarms, and 12 of them are lowered gate arms, the deferred gate
handling. Processing runs at ≥41 fps on a laptop CPU. The ~3 s trapped-van
clips are missed at the 10 s default.

## Known limitations and next steps

1. **Gate arms (deferred).** On low-angle footage, lowered arms lie across the
   rails in the image and stay down for a minute or more. They are the
   dominant false-alarm source on the team clips. The planned fix, from the
   review, is a gates-down reference and a mask over the arm's sweep while it
   moves, keyed on gate state.
2. **References.** The bootstrap bakes in anything present during most of its
   window (test `test_bootstrap_bakes_in_…`). For deployment, save a
   verified-empty reference per camera and lighting condition
   (`make-reference`) and pass several with `--reference`.
3. **Short stops.** clip07 and clip08 show a van trapped for about 3 s before
   impact. They are missed at the 10 s default and caught at 3 s. The alarm
   time is a policy decision to set with stakeholders.
4. **2D geometry.** An unknown object *in front of* the zone looks like one on
   it. Hand-drawn zones on low-angle YouTube footage are thin, 20–25 px bands.
   A higher camera and the rail-segmentation zone would both help.
5. **The per-cell rules are hand-tuned.** The change detector sits behind a
   small interface (`CellChangeDetector.compute`). Once there's labelled data,
   replace it with a learned occupied/empty patch classifier (Pamuła-style).
6. **Data.** The evaluation needs **hours** of unedited footage per camera,
   including night and rain, to measure false alarms per hour. The literature
   doesn't report this, so it would be a genuine contribution.
7. Not yet measured: night footage, rain, real SuBSENSE absorption time (run
   `absorption_demo.py` where `pybgs` is installed), and Jetson Orin speed.
