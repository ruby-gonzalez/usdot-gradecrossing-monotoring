"""E31: David's new pipeline (github.com/DavidAleSan00/gradecrossing-monitoring-cv, commit 2ee9872) on our 23 recordings.

Runs his `pipeline.controller.run_pipeline` unchanged with his default configuration (configs/default.yaml: YOLO26n 640 px,
BoT-SORT, every 2nd frame, vehicle in zone = >= 30% of the box, vehicle alert 3 s, debris alert 2 s, MOG2 learning only
while no detection is in the zone). No video outputs are written. Only the zone polygon is ours:
  rail   the redrawn rail zone (data/zones_v2)
  area   rail zone + too-close areas (outline of their union)
Environment: our .venv-vjepa (Ultralytics 8.4.115; his pin is 8.4.78).

    .venv-vjepa/bin/python experiments/david_v2/run_david_v2.py --recording 10th_DSCF0270 --zone rail
Writes data/david_v2/<zone>/<recording>.json (per processed frame: time, status, cause; alert / occupancy intervals)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DAVID = ROOT.parent / "david_gradecrossing_cv"
sys.path.insert(0, str(DAVID))
from pipeline.config import load_config  # noqa: E402
from pipeline.controller import run_pipeline  # noqa: E402

OUT = ROOT / "data" / "david_v2"


def zone_points(rec, kind):
    z = json.loads((ROOT / "data" / "zones_v2" / f"{rec}.json").read_text())
    if kind == "rail":
        return np.round(np.float32(z["rail"])).astype(np.int32)
    m = np.zeros((720, 1280), np.uint8)
    cv2.fillPoly(m, [np.round(np.float32(z["rail"])).astype(np.int32)], 255)
    for q in z["approach"]:
        cv2.fillPoly(m, [np.round(np.float32(q)).astype(np.int32)], 255)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cs, key=cv2.contourArea)
    return cv2.approxPolyDP(c, 2.0, True).reshape(-1, 2).astype(np.int32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recording", required=True)
    ap.add_argument("--zone", choices=["rail", "area"], required=True)
    a = ap.parse_args()
    out = OUT / a.zone / f"{a.recording}.json"
    if out.exists():
        print(f"{a.recording} [{a.zone}] already done"); return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg = load_config(DAVID / "configs" / "default.yaml")
    cfg.model.path = str(DAVID / "weights" / "yolo26n.pt")
    from ultralytics import YOLO
    model = YOLO(cfg.model.path)
    site, name = a.recording.split("_", 1)
    video = ROOT / "data" / "railwayvids" / site / "unclipped" / f"{name}.MP4"
    tic = time.perf_counter()
    res = run_pipeline(str(video), model, zone_points(a.recording, a.zone), cfg, run_paths=None)
    iv = lambda evs: [{k: (v if isinstance(v, (int, float, str, type(None))) else str(v)) for k, v in vars(e).items()} for e in evs]
    json.dump({"recording": a.recording, "zone": a.zone, "commit": "2ee9872", "seconds": round(time.perf_counter() - tic, 1),
               "frames": [[r.time_s, r.status, r.alert_cause, r.vehicle_detected_in_zoi, r.vehicle_dwell_s, r.debris_persistence_s,
                           r.background_ready] for r in res.frame_log],
               "alerts": iv(res.alert_events), "occupancy": iv(res.occupancy_events)}, open(out, "w"))
    print(f"{a.recording} [{a.zone}]: {len(res.frame_log)} frames, {len(res.alert_events)} alerts, "
          f"{time.perf_counter() - tic:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
