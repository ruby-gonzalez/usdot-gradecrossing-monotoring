"""E13: Gael's pipeline (gaels_branch, bgs_playground/new_pipeline.py) on the railwayvids recordings.

Gael's alarm loop is `annotate_full_video` (new_pipeline.py lines 329-368). This harness imports his
functions unchanged (`detect_blobs`, `blobs_to_detections`, `build_tracker`, `ROIStabilizer`) and
repeats that loop line for line, but without drawing or `imshow`, and logs for every frame:
the confirmed tracks (id, box, dwell, foot inside the ROI), the alarm status, all foreground blobs
of >= 300 px (before Gael's area filter) and the foreground fraction inside the ROI.

Real SuBSENSE comes from bgslibrary built from source (data/gael_eval/_build, see README.md), not the
MOG2 shim in gaels_branch/.venv. Its raw masks are saved losslessly (FFV1), so `--replay` can re-run
the blob / tracker / dwell stages with other parameters without recomputing SuBSENSE.

    G=../gaels_branch/.venv/bin/python
    $G experiments/gael_eval/run_gael.py --recording 10th_DSCF0270                 # Gael defaults
    $G experiments/gael_eval/run_gael.py --recording 10th_DSCF0270 --replay --tag wide --min-area 1500 --max-area 200000
Outputs: data/gael_eval/<tag>/<recording>.jsonl.gz (+ masks/<recording>.mkv for the full run)
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[2]
GAEL = ROOT.parent / "gaels_branch" / "bgs_playground"
PYBGS = ROOT / "data" / "gael_eval" / "_build" / "bgs-build"
sys.path.insert(0, str(PYBGS))          # real bgslibrary first (gaels_branch/.venv has a MOG2 shim named pybgs)
sys.path.insert(1, str(GAEL))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
import pybgs as bgs  # noqa: E402
from blob_analysis import detect_blobs  # noqa: E402
from new_pipeline import blobs_to_detections, build_tracker, load_zone_json  # noqa: E402
from Stabilization import ROIStabilizer  # noqa: E402

assert "_build" in bgs.__file__, f"wrong pybgs: {bgs.__file__}"
DATA = ROOT / "data" / "railwayvids"
ZONES = ROOT / "experiments" / "railwayvids" / "zones"
OUT = ROOT / "data" / "gael_eval"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recording", required=True)
    ap.add_argument("--tag", default="default")
    ap.add_argument("--replay", action="store_true", help="read SuBSENSE masks of the 'default' run instead of recomputing")
    ap.add_argument("--min-area", type=int, default=3800)     # annotate_full_video defaults
    ap.add_argument("--max-area", type=int, default=10000)
    ap.add_argument("--max-age", type=int, default=30)
    ap.add_argument("--n-init", type=int, default=3)
    ap.add_argument("--dwell-frames", type=int, default=30)
    ap.add_argument("--no-stabilize-roi", dest="stabilize", action="store_false")
    ap.add_argument("--max-seconds", type=float)
    args = ap.parse_args()

    site, name = args.recording.split("_", 1)
    video = DATA / site / "unclipped" / f"{name}.MP4"
    zone = load_zone_json(ZONES / f"{args.recording}.json")
    out_dir = OUT / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config").mkdir(exist_ok=True)               # bgslibrary reads/writes ./config/SuBSENSE.xml
    os.chdir(out_dir)
    if (out_dir / f"{args.recording}.done").exists():
        print(f"{args.recording} [{args.tag}] already done", flush=True)
        return 0

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    mask_path = OUT / "default" / "masks" / f"{args.recording}.mkv"
    if args.replay:
        mcap = cv2.VideoCapture(str(mask_path))
        algorithm, mwriter = None, None
    else:
        algorithm = bgs.SuBSENSE()
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        mwriter = cv2.VideoWriter(str(mask_path), cv2.VideoWriter_fourcc(*"FFV1"), fps, (w, h), isColor=False)
    tracker = build_tracker(max_age=args.max_age, n_init=args.n_init, use_gpu=torch.cuda.is_available())

    stabilizer = None
    if args.stabilize:                                      # run(): ref_frame = first frame for a --zone-json ROI
        ok, first = cap.read()
        stabilizer = ROIStabilizer(first, zone) if ok else None
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    zmask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(zmask, [zone.astype(np.int32)], 255)
    zpix = max(1, int((zmask > 0).sum()))
    log = gzip.open(out_dir / f"{args.recording}.jsonl.gz", "wt")
    log.write(json.dumps({"recording": args.recording, "fps": fps, "size": [w, h], "zone": zone.tolist(),
                          "params": vars(args)}) + "\n")
    dwell: dict = {}
    k, tic = 0, time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok or (args.max_seconds and k / fps >= args.max_seconds):
            break
        if algorithm is not None:
            fg_mask = algorithm.apply(frame)
            mwriter.write(fg_mask)
        else:
            ok, m = mcap.read()
            if not ok:
                break
            fg_mask = m[:, :, 0] if m.ndim == 3 else m
        # --- Gael's loop (new_pipeline.annotate_full_video), unchanged except that blobs >= 300 px are logged ---
        all_blobs, cleaned = detect_blobs(fg_mask, min_area=300, max_area=None)
        blobs = [b for b in all_blobs if b.area >= args.min_area and (args.max_area is None or b.area <= args.max_area)]
        detections = blobs_to_detections(blobs)
        tracks = tracker.update_tracks(detections, frame=frame)
        zone_now = stabilizer.stabilize(frame) if stabilizer is not None else zone
        seen_ids, trk = set(), []
        for track in tracks:
            if not track.is_confirmed():
                continue
            seen_ids.add(track.track_id)
            left, top, right, bottom = track.to_ltrb()
            foot = (float((left + right) / 2), float(bottom))
            inside = cv2.pointPolygonTest(zone_now.astype(np.int32), foot, False) >= 0
            dwell[track.track_id] = dwell.get(track.track_id, 0) + 1 if inside else 0
            trk.append([track.track_id, round(float(left), 1), round(float(top), 1), round(float(right), 1),
                        round(float(bottom), 1), dwell[track.track_id], int(inside)])
        for tid in set(dwell) - seen_ids:
            del dwell[tid]
        status = any(v >= args.dwell_frames for v in dwell.values())
        # --- end of Gael's loop ---
        rec = {"t": round(k / fps, 3), "alarm": int(status), "tracks": trk,
               "blobs": [[*b.bbox, b.area] for b in all_blobs],
               "zone_fg": round(float((cleaned[zmask > 0] > 0).sum()) / zpix, 4)}
        if stabilizer is not None and not np.allclose(zone_now, zone):
            rec["zone_shift"] = np.round(zone_now - zone, 1).mean(axis=0).tolist()
        log.write(json.dumps(rec, separators=(",", ":")) + "\n")
        k += 1
        if k % 3000 == 0:
            print(f"{args.recording} [{args.tag}] {k} frames, {k / (time.perf_counter() - tic):.1f} fps", flush=True)
    log.close()
    if mwriter is not None:
        mwriter.release()
    (out_dir / f"{args.recording}.done").write_text(f"{k} frames, {time.perf_counter() - tic:.0f} s\n")
    print(f"{args.recording} [{args.tag}] done: {k} frames in {time.perf_counter() - tic:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
