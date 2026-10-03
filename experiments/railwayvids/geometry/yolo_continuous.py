"""YOLO11n over every full recording (5 detections per second), no V-JEPA involved.

Output: data/railwayvids_work/yolo_full/<recording>.json: per sampled frame the time (s)
and boxes [x1, y1, x2, y2, class, conf] in 1280x720 pixels.

    ../gaels_branch/.venv/bin/python experiments/railwayvids/geometry/yolo_continuous.py --device mps
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "railwayvids"
OUT = ROOT / "data" / "railwayvids_work" / "yolo_full"
KEEP = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
RATE = 5.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/yolo11n.pt")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(ROOT / args.weights))
    for path in sorted(DATA.glob("*/unclipped/*.MP4")):
        rec = f"{path.parts[-3]}_{path.stem}"
        out = OUT / f"{rec}.json"
        if out.exists():
            continue
        tic = time.perf_counter()
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        every = max(1, int(round(fps / RATE)))
        frames, k, batch, times = [], 0, [], []

        def flush():
            for t, res in zip(times, model.predict(batch, conf=0.25, imgsz=args.imgsz, classes=list(KEEP),
                                                   verbose=False, device=args.device)):
                boxes = [[round(v, 1) for v in b] + [KEEP[int(c)], round(float(p), 3)]
                         for b, c, p in zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist(), res.boxes.conf.tolist())]
                frames.append({"t": round(t, 3), "boxes": boxes})
            batch.clear(); times.clear()

        while True:
            ok = cap.grab()
            if not ok:
                break
            if k % every == 0:
                ok, f = cap.retrieve()
                if ok:
                    batch.append(f); times.append(k / fps)
                    if len(batch) == 16:
                        flush()
            k += 1
        if batch:
            flush()
        out.write_text(json.dumps({"recording": rec, "fps": fps, "frames": frames}))
        print(f"{rec}: {len(frames)} frames in {time.perf_counter() - tic:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
