"""YOLO + ByteTrack on every dataset segment clip (5 detections per second).

Output: data/railwayvids_work/<out-name>/<segment_id>.json with, per sampled frame,
the time (s, relative to the clip) and boxes [x1, y1, x2, y2, class, conf, track_id]
in 1280x720 pixels of the recording's reference view.

    # baseline (what the first comparison used)
    ../gaels_branch/.venv/bin/python experiments/railwayvids/geometry/detect_segments.py
    # improvements: larger detector, higher resolution, frames stabilised to the reference
    ../gaels_branch/.venv/bin/python experiments/railwayvids/geometry/detect_segments.py \
        --weights weights/yolo11m.pt --imgsz 1280 --device mps --stabilize --out-name detections_m1280_stab

With --stabilize each frame is registered to the recording's median background with the
occupancy monitor's reference-anchored aligner (LK + RANSAC, brightness-normalised, last
good pose held through brief failures) and warped into reference coordinates before
detection, so boxes, zones and stationarity all live in one shake-free frame.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "occupancy_monitor"))
from crossing_monitor.alignment import FrameAligner  # noqa: E402
from crossing_monitor.config import AlignmentConfig  # noqa: E402

DS = ROOT / "data" / "railway_crossing_stops_v1"
WORK = ROOT / "data" / "railwayvids_work"
KEEP = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
RATE = 5.0


def aligner_for(rec: str) -> FrameAligner:
    ref = cv2.cvtColor(cv2.imread(str(WORK / "refs" / f"{rec}.png")), cv2.COLOR_BGR2GRAY)
    ref[:60] = 0                                             # timestamp overlay
    poly = np.asarray(json.loads((WORK / "zones" / f"{rec}.json").read_text())["vertices"], np.float32)
    zone = np.zeros(ref.shape, np.uint8)
    cv2.fillPoly(zone, [np.round(poly).astype(np.int32)], 255)
    cfg = AlignmentConfig(max_corners=500, min_distance=20, max_translation_fraction=0.1)
    return FrameAligner(ref, cfg, cv2.dilate(zone, np.ones((41, 41), np.uint8)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/yolo11n.pt")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--stabilize", action="store_true")
    ap.add_argument("--out-name", default="detections")
    args = ap.parse_args()
    out_dir = WORK / args.out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(DS / "annotations" / "segments.csv")))
    stats = {"aligned": 0, "identity": 0, "held": 0, "failed": 0}
    for i, r in enumerate(rows):
        out = out_dir / f"{r['segment_id']}.json"
        if out.exists():
            continue
        model = YOLO(str(ROOT / args.weights))              # fresh tracker state per clip
        aligner = aligner_for(r["recording"]) if args.stabilize else None
        cap = cv2.VideoCapture(str(DS / r["clip_file"]))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        every = max(1, int(round(fps / RATE)))
        frames, k, shifts = [], 0, []
        while True:
            ok = cap.grab()
            if not ok:
                break
            if k % every == 0:
                ok, f = cap.retrieve()
                if aligner is not None:
                    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY); g[:60] = 0
                    res_a = aligner.estimate(g, k / fps)
                    stats[res_a.status] = stats.get(res_a.status, 0) + 1
                    shifts.append(float(np.hypot(res_a.dx, res_a.dy)))
                    f = aligner.warp(f, res_a)
                res = model.track(f, persist=True, tracker="bytetrack.yaml", conf=0.25, imgsz=args.imgsz,
                                  classes=list(KEEP), verbose=False, device=args.device)[0]
                boxes = []
                if res.boxes is not None and len(res.boxes):
                    ids = res.boxes.id.int().tolist() if res.boxes.id is not None else [-1] * len(res.boxes)
                    for b, c, p, tid in zip(res.boxes.xyxy.tolist(), res.boxes.cls.int().tolist(),
                                            res.boxes.conf.tolist(), ids):
                        boxes.append([round(v, 1) for v in b] + [KEEP[c], round(p, 3), tid])
                frames.append({"t": round(k / fps, 3), "boxes": boxes})
            k += 1
        out.write_text(json.dumps({"segment_id": r["segment_id"], "fps": fps, "frames": frames,
                                   "max_shift_px": max(shifts) if shifts else 0.0}))
        if (i + 1) % 20 == 0:
            print(f"{i + 1}/{len(rows)}  alignment: {stats}", flush=True)
    print(f"done. alignment: {stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
