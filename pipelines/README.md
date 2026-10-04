# Pipelines

Four runnable versions of the grade-crossing obstruction detector. Each takes one video and its
danger-zone polygon and writes `alarms.json` + `summary.json`. Results of every experiment that
compared them: [`../EXPERIMENTS.md`](../EXPERIMENTS.md).

| Pipeline | Command | What raises an alarm | Needs |
|---|---|---|---|
| **YOLO only** (best for vehicles) | `python -m pipelines.yolo_only.run` | a detected vehicle stands still ≥ 3 s with its footprint on the rail band (`--policy on-track`) or on / within 0.75 box-heights of it (`--policy merged`, default) | ultralytics, `weights/yolo11n.pt` |
| **V-JEPA only** | `python -m pipelines.vjepa_only.run` | some patch of the danger zone stays different from the camera's normal view for ~3 s (anything, known class or not) | torch, transformers (downloads `facebook/vjepa2-vitl-fpc64-256`, ~1.2 GB) |
| **V-JEPA + YOLO** (V-JEPA gates YOLO) | `python -m pipelines.vjepa_yolo.run` | a YOLO alarm that overlaps a V-JEPA candidate | both of the above |
| **Occupancy monitor** (classical, no deep learning required) | `python -m pipelines.occupancy.run` | cells of the zone differ from an empty-crossing reference for ≥ N s (dwell timers, stability gate); optional YOLO for labels / trains / occlusion | numpy, opencv (ultralytics optional) |

Run from the repository root, for example:

```bash
V=data/railwayvids/10th/unclipped/DSCF0270.MP4
Z=experiments/railwayvids/zones/10th_DSCF0270.json
python -m pipelines.yolo_only.run  --video $V --zone $Z --out-dir runs/yolo   --device mps
python -m pipelines.vjepa_only.run --video $V --zone $Z --out-dir runs/vjepa  --device mps
python -m pipelines.vjepa_yolo.run --video $V --zone $Z --out-dir runs/combo  --device mps   # reuses nothing; runs both
python -m pipelines.occupancy.run  --video $V --zone $Z --out-dir runs/occ --alarm-seconds 3 --no-video
```

- `--device`: `mps` (Apple), `cuda` / `0` (NVIDIA) or `cpu`.
- `--max-seconds N` processes only the first N seconds.

Expensive intermediate files (`detections.json`, `reference.npy`, `scan.npz`) are reused when you run
again into the same `--out-dir`. Delete them to recompute.

## Inputs
- **Video:** any OpenCV-readable file. All parameters are in seconds, so frame rate doesn't matter.
- **Zone:** a JSON polygon in the video's own pixel coordinates: `{"vertices": [[x, y], ...]}` or a bare
  list. This is the format of Gael's `track_corridor.json`. Zones for the 23 railwayvids recordings
  are in `experiments/railwayvids/zones/`, and for the 8 team clips in `occupancy_monitor/zones/`.
- **YOLO weights:** `weights/yolo11n.pt`. Ultralytics downloads it if the path doesn't exist; pass
  `--weights yolo11n.pt` to download into the current folder.

## Outputs (`alarms.json`)
- **YOLO only:** `[{start, end, events: [{start, end, alarm_at, kind: on|close, stationary_s, footprint_overlap,
  footprint_dist_box_heights, box}]}]`, with times in seconds into the video.
- **V-JEPA only:** `[{start, end, alarm_at, peak_score, patch_row_col}]`.
- **Combined:** the YOLO-only format, filtered.
- **Occupancy:** `events.jsonl`, `status.jsonl` and `summary.json` (see `occupancy_monitor/README.md`).

## Environment
```bash
python -m venv .venv && . .venv/bin/activate
pip install -r pipelines/requirements.txt
```
The experiments used two environments; exact versions are listed in `EXPERIMENTS.md`
(Environments). Detector boxes vary slightly between torch, opencv and ultralytics versions. On
`10th_DSCF0270`, the pipeline under torch 2.14 / opencv 5.0 found 10,297 boxes and 4 alarms; the
experiment environment found 10,326 boxes and 5 alarms. Given identical detections, the pipeline
code reproduces the experiment alarms exactly. That was checked on the same recording, and the
V-JEPA candidates are also identical.

## Code layout
```
pipelines/common/geometry.py   zone mask, footprint vs rail band, ID-free stationarity, stop events
pipelines/common/yolo.py       YOLO over a video at 5 fps
pipelines/common/vjepa.py      V-JEPA 2 windows, per-camera reference, distance scan, persistence candidates
pipelines/<name>/run.py        one command per pipeline
occupancy_monitor/             the occupancy monitor package (its own README and tests)
experiments/                   evaluation scripts that produced every number in EXPERIMENTS.md
```
