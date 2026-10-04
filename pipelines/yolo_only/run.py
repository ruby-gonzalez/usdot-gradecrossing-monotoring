"""YOLO-only pipeline: COCO YOLO11 + ID-free stationarity + footprint geometry.

ALARM when a vehicle stands still >= 3 s with its footprint on the rail band ("on-track"
policy) or on / within 0.75 box-heights of it ("merged" policy: on the tracks OR too close).

    python -m pipelines.yolo_only.run --video rec.MP4 --zone zone.json --out-dir out/yolo \
        [--policy merged|on-track] [--close 0.75] [--stationary 3] \
        [--weights weights/yolo11n.pt] [--imgsz 960] [--device mps] [--max-seconds 120]

Writes detections.json (reused if present), alarms.json, summary.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from pipelines.common.geometry import StationaryClusters, Zone, merge_intervals, stop_events
from pipelines.common.yolo import detect_video


def run(video: str, zone_path: str, out_dir: Path, policy: str = "merged", close: float = 0.75,
        stationary: float = 3.0, weights: str = "weights/yolo11n.pt", imgsz: int = 960,
        device: str | None = None, max_seconds: float | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    det_path = out_dir / "detections.json"
    tic = time.perf_counter()
    if det_path.exists():
        det = json.loads(det_path.read_text())
    else:
        det = detect_video(video, weights=weights, imgsz=imgsz, device=device, max_seconds=max_seconds)
        det_path.write_text(json.dumps(det))
    t_detect = time.perf_counter() - tic
    zone = Zone.load(zone_path, tuple(det["size"]))
    clusters = StationaryClusters()
    for fr in det["frames"]:
        clusters.update(fr["t"], fr["boxes"])
    events = stop_events(clusters.finish(), zone, stationary, close if policy == "merged" else None)
    alarms = [{"start": a, "end": b, "events": [e for e in events if a <= e["alarm_at"] <= b + 1e-6]}
              for a, b in merge_intervals([(e["alarm_at"], e["end"]) for e in events])]
    duration = det["frames"][-1]["t"] if det["frames"] else 0.0
    summary = {"pipeline": "yolo_only", "video": str(video), "zone": str(zone_path), "policy": policy,
               "close_box_heights": close if policy == "merged" else None, "stationary_s": stationary,
               "weights": weights, "imgsz": imgsz, "video_seconds": round(duration, 1),
               "alarms": len(alarms), "alarms_per_hour": round(len(alarms) / max(duration / 3600, 1e-6), 1),
               "detect_seconds": round(t_detect, 1)}
    (out_dir / "alarms.json").write_text(json.dumps(alarms, indent=1))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True); ap.add_argument("--zone", required=True)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--policy", choices=["merged", "on-track"], default="merged")
    ap.add_argument("--close", type=float, default=0.75); ap.add_argument("--stationary", type=float, default=3.0)
    ap.add_argument("--weights", default="weights/yolo11n.pt"); ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--device"); ap.add_argument("--max-seconds", type=float)
    a = ap.parse_args()
    s = run(a.video, a.zone, a.out_dir, a.policy, a.close, a.stationary, a.weights, a.imgsz, a.device, a.max_seconds)
    print(json.dumps(s, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
