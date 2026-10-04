# Grade-crossing data: what is where

All video data and files derived from it for the crossing-monitor experiments. Code lives in the
repo (`occupancy_monitor/`, `experiments/`). This folder is not in git.

| Folder / file | Size | What it is | Upload to Drive? |
|---|---|---|---|
| **`railway_crossing_stops_v2/`** (and **`railway_crossing_stops_v2.zip`**, the same thing zipped) | 2.6 GB | **The labelled dataset.** 355 short clips of vehicles stopped on the tracks, stopped near them, and normal traffic, each labelled by a human reviewer. Includes clips, thumbnails, `annotations/segments.csv`, zones and an empty-scene image per camera. Self-contained; read its own `README.md`. | **Yes**: upload the zip |
| `railway_crossing_stops_v1/` (+ `.zip`) | 1.7 GB | Previous version (281 segments). Everything in it is also in v2. | No: superseded by v2 |
| `railwayvids/` | 5.9 GB | The raw recordings the dataset was cut from: `10th/` and `bicentennial/`, each with `unclipped/` (23 full ~10-min videos), `ontracks/` and `normal/` (the original 11-s labelled clips). | Already on Drive (the `railwayvidsJEPA` folder) |
| `railwayvids_work/` | 370 MB | Intermediate files from the experiments. Only needed to reproduce or extend them (list below). | Optional |
| `clips/` | 82 MB | The 8 earlier team clips (`clip01`–`clip08`, from `dataset-pipeline/data/manifests/videos.yaml`) used for the first occupancy-monitor tests. | Already on Drive |
| `../stop_candidate_labels.json`, `yolo_only_labels.json` | 70 KB | The reviewer's raw labels and notes from the two review pages (V-JEPA candidates; YOLO-only alarms). Already folded into the dataset; also saved in the repo under `experiments/railwayvids/dataset/`. | Inside the dataset |

## How to use the labelled dataset
1. Download and unzip `railway_crossing_stops_v2.zip`.
2. Open `annotations/segments.csv` in Excel or Google Sheets. There's one row per clip: label (`stop` /
   `near` / `moving` / `unsure`), finer sub-label, tags (night, severe weather, camera shake…),
   the reviewer's note, and the exact time in the source recording.
3. Watch clips in `clips/<label>/`, or skim `thumbnails/`.
4. For code, see the "Start here" section of the dataset's `README.md` (pandas snippet). Split
   train and test **by recording**, because clips from the same recording are near-duplicates in scenery.

## `railwayvids_work/`: intermediate files

| Item | Content | Made by (`experiments/railwayvids/…`) |
|---|---|---|
| `refs/<recording>.png` | median background ("empty crossing") of each recording | `make_refs.py` |
| `zones/<recording>.json` | danger-zone polygon per recording (1280×720 px) | `make_zones.py` |
| `vjepa/` | V-JEPA 2 per-camera reference features and features of the original clips | `vjepa_extract.py` |
| `scan/<recording>.npz` | V-JEPA distance-to-normal for every second of every recording | `vjepa_scan.py` |
| `review/` | the candidate review page (`index.html`) and `candidates.json` | `make_review.py` |
| `annotations_v2.json` (`_v1` older) | labels + sub-labels and tags derived from the notes | `dataset/derive_labels.py` |
| `detections*/` | YOLO detections per dataset clip (four detector variants) | `geometry/detect_segments.py` |
| `vjepa_tiles/` | high-resolution V-JEPA distances per dataset clip | `geometry/vjepa_tiles.py` |
| `yolo_full/` | YOLO detections over every full recording | `geometry/yolo_continuous.py` |
| `review_yolo_only/` | review page for alarms only the YOLO-only system raised | `geometry/yolo_only_eval.py --review` |

## Privacy
Public roads; vehicles and licence plates are visible. Keep the data within the project, and blur
before any public release.
