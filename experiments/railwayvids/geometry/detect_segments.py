"""YOLO11n + ByteTrack on every dataset segment clip (5 detections per second).

Output: data/railwayvids_work/detections/<segment_id>.json with, per sampled frame,
the time (s, relative to the clip) and boxes [x1, y1, x2, y2, class, conf, track_id]
in 1280x720 source pixels.

    ../gaels_branch/.venv/bin/python experiments/railwayvids/geometry/detect_segments.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[3]
DS = ROOT / "data" / "railway_crossing_stops_v1"
OUT = ROOT / "data" / "railwayvids_work" / "detections"
WEIGHTS = ROOT / "weights" / "yolo11n.pt"
KEEP = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
RATE = 5.0


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(DS / "annotations" / "segments.csv")))
    for i, r in enumerate(rows):
        out = OUT / f"{r['segment_id']}.json"
        if out.exists():
            continue
        model = YOLO(str(WEIGHTS))                # fresh tracker state per clip
        cap = cv2.VideoCapture(str(DS / r["clip_file"]))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        every = max(1, int(round(fps / RATE)))
        frames, k = [], 0
        while True:
            ok = cap.grab()
            if not ok:
                break
            if k % every == 0:
                ok, f = cap.retrieve()
                res = model.track(f, persist=True, tracker="bytetrack.yaml", conf=0.25, imgsz=960,
                                  classes=list(KEEP), verbose=False, device="cpu")[0]
                boxes = []
                if res.boxes is not None and len(res.boxes):
                    ids = res.boxes.id.int().tolist() if res.boxes.id is not None else [-1] * len(res.boxes)
                    for b, c, p, tid in zip(res.boxes.xyxy.tolist(), res.boxes.cls.int().tolist(),
                                            res.boxes.conf.tolist(), ids):
                        boxes.append([round(v, 1) for v in b] + [KEEP[c], round(p, 3), tid])
                frames.append({"t": round(k / fps, 3), "boxes": boxes})
            k += 1
        out.write_text(json.dumps({"segment_id": r["segment_id"], "fps": fps, "frames": frames}))
        if (i + 1) % 20 == 0:
            print(f"{i + 1}/{len(rows)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
