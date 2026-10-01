"""Score the occupancy monitor on the railwayvids clips (clip-level: did it alarm?).

Reference = median background of the clip's source recording; zone = that
recording's danger zone; alarm after 3 s (the "on tracks" label means a full stop
of more than 3 s). Clip score for ROC = the longest region dwell seen in the clip.

    .venv/bin/python experiments/railwayvids/occupancy_eval.py              # no detector
    ../gaels_branch/.venv/bin/python experiments/railwayvids/occupancy_eval.py --detector weights/yolo11n.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "occupancy_monitor"))
from crossing_monitor import CrossingMonitor, MonitorConfig  # noqa: E402
from crossing_monitor.zone import load_polygon  # noqa: E402

DATA = ROOT / "data" / "railwayvids"
WORK = ROOT / "data" / "railwayvids_work"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector")
    ap.add_argument("--alarm-seconds", type=float, default=3.0)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    clips = json.loads((WORK / "vjepa" / "clips.json").read_text())
    over = {"occupancy": {"alarm_seconds": args.alarm_seconds, "warning_seconds": min(1.5, args.alarm_seconds / 2)}}
    if args.detector:
        over["detector"] = {"weights": str((ROOT / args.detector).resolve())}
    cfg = MonitorConfig.load(overrides=over)
    rows = []
    for c in clips:
        ref = cv2.imread(str(WORK / "refs" / f"{c['recording']}.png"))
        cap = cv2.VideoCapture(str(DATA / c["clip"]))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        records = []
        mon = CrossingMonitor(cfg, load_polygon(WORK / "zones" / f"{c['recording']}.json"), size, [ref],
                              event_sink=records.append)
        best, i, t = 0.0, 0, 0.0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = i / fps
            mon.process(frame, t)
            regs = mon.timers.regions(0.3, cfg.frame.cell_size)
            if regs:
                best = max(best, max(r.dwell for r in regs))
            for tc in mon.track_dwell.state.values():
                best = max(best, t - tc["since"])
            i += 1
        mon.finish(t)
        alarms = [r for r in records if r["type"] == "alarm"]
        rows.append({**c, "score": round(best, 2), "alarm": bool(alarms),
                     "alarm_at": alarms[0]["t"] if alarms else None,
                     "alarm_label": alarms[0]["label"] if alarms else None})
        print(f"{c['id']:28s} label={c['label']} alarm={int(bool(alarms))} score={best:5.1f}", flush=True)
    out = args.out or ROOT / "experiments" / "railwayvids" / f"occupancy_{'det' if args.detector else 'nodet'}.json"
    out.write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
