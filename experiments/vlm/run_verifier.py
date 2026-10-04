"""E11: the VLM as verifier and describer of alarms raised by the YOLO geometry rule.

Alarms = E8 YOLO-only merged-policy alarms over all 23 recordings (YOLO11n detections in
data/railwayvids_work/yolo_full, ID-free stationarity >= 3 s, footprint on or within 0.75 box-heights
of the rail band, intervals merged). For each alarm, vehicle 1 = the event that raised it (an
on-track event first, else the longest). 6 frames over its stop (capped at 15 s) are taken from the
original recording, with vehicle 1 boxed green and labelled "1" at its detected position. No zone overlay.

The VLM is asked to confirm or reject the alarm and to describe the event for an operator.

    .venv-vlm/bin/python experiments/vlm/run_verifier.py
Outputs: data/vlm_runs/<model>/verifier.jsonl (+ frames/verifier/...)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT))
from run_vlm import H, W  # noqa: E402
from run_vlm_v2 import draw_box  # noqa: E402
from pipelines.common.geometry import StationaryClusters, Zone, merge_intervals  # noqa: E402

DATA = ROOT / "data" / "railwayvids"
YOLO_FULL = ROOT / "data" / "railwayvids_work" / "yolo_full"
ZONES = ROOT / "experiments" / "railwayvids" / "zones"

PROMPT = """You are assisting the operator of a railway grade-crossing monitoring system. A fixed traffic camera watches a road that crosses railway tracks. You are given {n} frames in time order, spanning {span:.0f} seconds (frame times: {times}).
The automatic system raised an ALARM: it believes the vehicle marked with the GREEN box labelled "1" is stopped ON the railway tracks or TOO CLOSE to them (past the stop line, within a few metres of the rails).
Check the frames and decide whether the alarm is correct for vehicle 1. Confirm it if vehicle 1 is stopped with any part over the rails, or stopped right next to the rails past the stop line. Reject it if vehicle 1 keeps moving, or is stopped well away from the rails, or the box is not on a real vehicle.
Reply with JSON only, no other text:
{{"confirm": true | false, "vehicle_stopped": true | false, "position": "over_rails" | "next_to_rails" | "away_from_rails", "vehicle_type": "short noun phrase", "description": "one sentence for the operator describing what vehicle 1 is doing", "confidence": 0.0-1.0}}"""


def alarms_for(rec: str, close: float = 0.75, stationary: float = 3.0) -> list[dict]:
    """E8 merged-policy alarms with the clusters that raised them."""
    zone = Zone.load(ZONES / f"{rec}.json", (1280, 720))
    sc = StationaryClusters()
    for fr in json.loads((YOLO_FULL / f"{rec}.json").read_text())["frames"]:
        sc.update(fr["t"], fr["boxes"])
    events = []
    for c in sc.finish():
        dur = c.last - c.start
        if dur < stationary:
            continue
        ov, dist = zone.relation(np.median(np.stack(c.boxes), axis=0))
        kind = "on" if ov >= 0.05 else ("close" if dist <= close else None)
        if kind:
            events.append({"cluster": c, "kind": kind, "alarm_at": c.start + stationary, "end": c.last, "dur": dur})
    out = []
    for a, b in merge_intervals([(e["alarm_at"], e["end"]) for e in events]):
        inside = [e for e in events if a <= e["alarm_at"] <= b + 1e-6]
        ev = max(inside, key=lambda e: (e["kind"] == "on", e["dur"]))
        out.append({"recording": rec, "start": a, "end": b, "event": ev})
    return out


def parse(text: str) -> dict:
    import re
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {"confirm": None, "parse_error": True}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        c = re.search(r'"confirm"\s*:\s*(true|false)', m.group(0))
        return {"confirm": None if not c else c.group(1) == "true", "parse_error": True}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen3-VL-8B-Instruct-4bit")
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template

    out_dir = ROOT / "data" / "vlm_runs" / args.model.split("/")[-1]
    res_path = out_dir / "verifier.jsonl"
    done = set()
    if res_path.exists():
        done = {json.loads(l)["alarm_id"] for l in res_path.read_text().splitlines()}
    alarms = [a for p in sorted(YOLO_FULL.glob("*.json")) for a in alarms_for(p.stem)]
    alarms = alarms[: args.limit] if args.limit else alarms
    print(f"{len(alarms)} geometry alarms", flush=True)
    model, processor = load(args.model)
    with open(res_path, "a") as fout:
        for i, al in enumerate(alarms):
            aid = f"{al['recording']}_{al['start']:.1f}"
            if aid in done:
                continue
            c = al["event"]["cluster"]
            site, name = al["recording"].split("_", 1)
            cap = cv2.VideoCapture(str(DATA / site / "unclipped" / f"{name}.MP4"))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            t0, t1 = c.start, min(c.last, c.start + 15.0)
            frames, times = [], []
            for t in np.linspace(t0, t1, args.frames):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
                ok, f = cap.read()
                if not ok:
                    continue
                f = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)
                k = int(np.argmin([abs(tt - t) for tt in c.times]))
                if abs(c.times[k] - t) <= 0.6:
                    f = draw_box(f, c.boxes[k])
                frames.append(f); times.append(float(t - t0))
            fdir = out_dir / "frames" / "verifier" / aid
            fdir.mkdir(parents=True, exist_ok=True)
            paths = []
            for k, im in enumerate(frames):
                p = fdir / f"{k}.jpg"; cv2.imwrite(str(p), im, [cv2.IMWRITE_JPEG_QUALITY, 90]); paths.append(str(p))
            text = PROMPT.format(n=len(paths), span=times[-1] - times[0], times=", ".join(f"{t:.1f}s" for t in times))
            formatted = apply_chat_template(processor, model.config, text, num_images=len(paths))
            tic = time.perf_counter()
            gen = generate(model, processor, formatted, image=paths, max_tokens=200, temperature=0.0, verbose=False)
            raw = gen.text if hasattr(gen, "text") else str(gen)
            rec = {"alarm_id": aid, "recording": al["recording"], "start": round(al["start"], 2), "end": round(al["end"], 2),
                   "kind": al["event"]["kind"], "stationary_s": round(al["event"]["dur"], 1),
                   "seconds": round(time.perf_counter() - tic, 2), "raw": raw, **parse(raw)}
            fout.write(json.dumps(rec) + "\n"); fout.flush()
            if (i + 1) % 25 == 0:
                print(f"{i + 1}/{len(alarms)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
