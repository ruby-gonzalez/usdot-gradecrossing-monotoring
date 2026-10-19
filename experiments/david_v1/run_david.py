"""E20: David's two-stage pipeline (dataset-pipeline branch, pipeline/runner.py) with four alarm-latch rules.

David's loop (run_pipeline) is repeated with his own functions, imported unchanged: ZOI stabilisation
(stabilize_zoi), MOG2 trained on the first 300 frames then frozen (train_mog2, apply_mog2_mask), YOLO + ByteTrack
every 5th frame (run_detection, check_vehicle_in_zoi), debris = foreground minus YOLO boxes inside the ZOI
(get_debris_mask), evaluate_status. Defaults: vehicle and debris thresholds 3 s, debris area 5000 px, conf 0.25.
Only the alarm-hold logic differs, and all four rules see exactly the same detections and masks:

  A as shipped   after the first ALARM in the video, the vehicle and debris timers are clamped to the threshold
                 for the rest of the video (any vehicle in the zone / any debris >= area is an immediate ALARM)
  B latch off    no clamping
  C hold         once ALARM fires, it stays while the zone is occupied (vehicle box in zone or debris >= area)
                 and releases after the zone has been empty for 2 s; the next alarm needs the full 3 s again
  D hold+grace   C, plus 1-s grace periods: a vehicle ID missing for <= 1 s keeps its timer; the debris timer only
                 resets after the debris has been below the area for > 1 s

Detector: COCO YOLO11n (David's fine-tuned best.pt is not available). Zone = our E8 zone polygon.

    .venv-vjepa/bin/python experiments/david_v1/run_david.py --recording 10th_DSCF0320 --start 280 --end 545
Writes data/david_eval/<recording>_<start>_<end>.npz (per frame: time, status per rule, timers, debris area)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DAVID = ROOT.parent / "dataset-pipeline"
sys.path.insert(0, str(DAVID))
from pipeline import config  # noqa: E402
from pipeline.perception import (VehicleTracker, apply_mog2_mask, check_vehicle_in_zoi, get_debris_mask,  # noqa: E402
                                 run_detection, train_mog2)
from pipeline.safety_logic import evaluate_status  # noqa: E402
from pipeline.zoi import build_zoi_mask, detect_feature_points, stabilize_zoi  # noqa: E402

OUT = ROOT / "data" / "david_eval"
RULES = ("A_shipped", "B_off", "C_hold", "D_hold_grace")
CODE = {"CLEAR": 0, "WARNING": 1, "ALARM": 2}
HOLD_CLEAR_S, GRACE_S = 2.0, 1.0


class GraceTracker(VehicleTracker):
    """VehicleTracker that keeps an ID's timer through gaps of <= GRACE_S seconds."""

    def __init__(self):
        super().__init__()
        self._last = {}

    def update(self, active_ids, current_time):
        for tid in active_ids:
            self._last[tid] = current_time
            self._timers.setdefault(tid, current_time)
        for tid in [t for t in self._timers if t not in active_ids and current_time - self._last.get(t, current_time) > GRACE_S]:
            del self._timers[tid]


def excerpt(rec, a, b):
    site, name = rec.split("_", 1)
    dst = OUT / "excerpts" / f"{rec}_{a:.0f}_{b:.0f}.mp4"
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-ss", str(a), "-i",
                        str(ROOT / "data" / "railwayvids" / site / "unclipped" / f"{name}.MP4"), "-t", str(b - a),
                        "-c:v", "libx264", "-crf", "16", "-preset", "fast", "-an", str(dst)], check=True)
    return dst


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recording", required=True)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=1e9)
    ap.add_argument("--weights", default=str(ROOT / "weights" / "yolo11n.pt"))
    args = ap.parse_args()
    from ultralytics import YOLO
    video = str(excerpt(args.recording, args.start, args.end))
    zoi_points = np.round(np.float32(json.load(open(ROOT / "experiments" / "railwayvids" / "zones" / f"{args.recording}.json"))["vertices"])).astype(np.int32)
    model = YOLO(args.weights)
    vth = tth = 3.0
    area, stride = config.AREA_THRESHOLD, config.YOLO_STRIDE

    mog2 = train_mog2(video)                                   # first 300 frames, then frozen
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    st = {r: {"trk": GraceTracker() if r == "D_hold_grace" else VehicleTracker(), "dstart": None, "dbelow": None,
              "first": None, "latched": False, "clear_since": None} for r in RULES}
    first_gray = first_points = None
    yolo_results, vehicle_in_zoi, active_ids = [], False, set()
    exclusion = np.zeros((h, w), np.uint8)
    log = {k: [] for k in ("t", "veh_in_zoi", "debris_px", *[f"{r}_status" for r in RULES], *[f"{r}_cause" for r in RULES],
                           *[f"{r}_vtime" for r in RULES])}
    k, tic = 0, time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        k += 1
        t = k / fps
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if k == 1:
            first_gray, first_points = gray, detect_feature_points(gray)
        zoi_mask = build_zoi_mask(frame.shape, stabilize_zoi(gray, first_gray, first_points, zoi_points))
        fg = apply_mog2_mask(frame, mog2)
        stride_frame = k % stride == 0
        if stride_frame:
            yolo_results = run_detection(model, frame)
            vehicle_in_zoi, active_ids, exclusion = check_vehicle_in_zoi(yolo_results, zoi_mask, frame.shape)
        debris = cv2.countNonZero(get_debris_mask(fg, exclusion, zoi_mask))
        occupied = vehicle_in_zoi or debris >= area
        for r in RULES:
            s = st[r]
            if stride_frame:
                s["trk"].update(active_ids, t)
            vtime = s["trk"].max_dwell(t)
            if r == "A_shipped" and s["first"] is not None:
                vtime = max(vtime, vth)
            if debris >= area:
                s["dbelow"] = None
                if s["dstart"] is None:
                    s["dstart"] = t
                dtime = t - s["dstart"]
                if r == "A_shipped" and s["first"] is not None:
                    dtime = max(dtime, tth)
            else:
                if r == "D_hold_grace" and s["dstart"] is not None:
                    s["dbelow"] = s["dbelow"] if s["dbelow"] is not None else t
                    if t - s["dbelow"] > GRACE_S:
                        s["dstart"] = s["dbelow"] = None
                    dtime = (t - s["dstart"]) if s["dstart"] is not None else 0.0
                else:
                    s["dstart"] = None
                    dtime = 0.0
            status, _ = evaluate_status(dtime, vtime, vehicle_in_zoi, tth, vth)
            cause = 0 if status != "ALARM" else (1 if (vehicle_in_zoi and vtime >= vth) else 2)
            if r in ("C_hold", "D_hold_grace"):
                if status == "ALARM":
                    s["latched"], s["clear_since"] = True, None
                elif s["latched"]:
                    if occupied:
                        s["clear_since"] = None
                    else:
                        s["clear_since"] = s["clear_since"] if s["clear_since"] is not None else t
                        if t - s["clear_since"] >= HOLD_CLEAR_S:
                            s["latched"] = False
                    if s["latched"]:
                        status, cause = "ALARM", 3                     # held
            if status == "ALARM" and s["first"] is None:
                s["first"] = t
            log[f"{r}_status"].append(CODE[status]); log[f"{r}_cause"].append(cause); log[f"{r}_vtime"].append(round(vtime, 2))
        log["t"].append(args.start + t); log["veh_in_zoi"].append(int(vehicle_in_zoi)); log["debris_px"].append(debris)
    cap.release()
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{args.recording}_{args.start:.0f}_{args.end:.0f}.npz", **{k: np.array(v) for k, v in log.items()},
                        fps=fps, seconds=time.perf_counter() - tic)
    print(f"{args.recording} {args.start:.0f}-{args.end:.0f}: {k} frames in {time.perf_counter() - tic:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
