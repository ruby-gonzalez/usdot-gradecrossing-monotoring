"""Combined pipeline: V-JEPA as stage 1 (candidate gate) + YOLO geometry as stage 2.

A YOLO-geometry alarm is kept only if it overlaps a V-JEPA candidate. On the 3.8 h of
railwayvids this cut false alarms from 5.3/h to 1.3/h but missed 16 of 169 real events
(recall 0.93 -> 0.84); see EXPERIMENTS.md (E8).

    python -m pipelines.vjepa_yolo.run --video rec.MP4 --zone zone.json --out-dir out/combined \
        [--policy merged|on-track] [--threshold 0.25] [--device mps] [--max-seconds 120]

Runs (or reuses) out-dir/vjepa and out-dir/yolo, then writes alarms.json and summary.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pipelines.common.geometry import overlaps
from pipelines.vjepa_only.run import run as run_vjepa
from pipelines.yolo_only.run import run as run_yolo


def run(video: str, zone: str, out_dir: Path, policy: str = "merged", threshold: float = 0.25,
        close: float = 0.75, weights: str = "weights/yolo11n.pt", imgsz: int = 960, device: str | None = None,
        max_seconds: float | None = None) -> dict:
    sv = run_vjepa(video, zone, out_dir / "vjepa", threshold, device=device, max_seconds=max_seconds)
    sy = run_yolo(video, zone, out_dir / "yolo", policy, close, weights=weights, imgsz=imgsz, device=device,
                  max_seconds=max_seconds)
    cands = json.loads((out_dir / "vjepa" / "alarms.json").read_text())
    yolo = json.loads((out_dir / "yolo" / "alarms.json").read_text())
    alarms = [a for a in yolo if any(overlaps(a["start"], a["end"], c["start"], c["end"]) for c in cands)]
    duration = sy["video_seconds"]
    summary = {"pipeline": "vjepa_yolo", "video": str(video), "zone": str(zone), "policy": policy,
               "vjepa_candidates": sv["alarms"], "yolo_alarms": sy["alarms"], "alarms": len(alarms),
               "alarms_per_hour": round(len(alarms) / max(duration / 3600, 1e-6), 1), "video_seconds": duration}
    (out_dir / "alarms.json").write_text(json.dumps(alarms, indent=1))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True); ap.add_argument("--zone", required=True)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--policy", choices=["merged", "on-track"], default="merged")
    ap.add_argument("--threshold", type=float, default=0.25); ap.add_argument("--close", type=float, default=0.75)
    ap.add_argument("--weights", default="weights/yolo11n.pt"); ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--device"); ap.add_argument("--max-seconds", type=float)
    a = ap.parse_args()
    print(json.dumps(run(a.video, a.zone, a.out_dir, a.policy, a.threshold, a.close, a.weights, a.imgsz, a.device,
                         a.max_seconds), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
