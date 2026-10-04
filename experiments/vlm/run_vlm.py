"""E9: zero-shot video-language model (VLM) on the labelled crossing segments, two conditions.

  A  raw frames
  B  the same frames with the danger zone (rail band) shaded red + outlined, and one sentence
     in the prompt saying what the red area is

Everything else is identical: model, frames, task definition, decoding (greedy, temperature 0).
The model runs locally (MLX on Apple silicon); no video leaves the machine.

    .venv-vlm/bin/python experiments/vlm/run_vlm.py [--model mlx-community/Qwen3-VL-8B-Instruct-4bit]
        [--frames 6] [--limit N] [--conditions A B]

Inputs : data/railway_crossing_stops_v2 (clips + annotations), experiments/railwayvids/zones
Outputs: data/vlm_runs/<model>/results.jsonl (one line per segment x condition, resumable),
         data/vlm_runs/<model>/frames/<condition>/<segment>/*.jpg (exactly what the model saw)
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DS = ROOT / "data" / "railway_crossing_stops_v2"
ZONES = ROOT / "experiments" / "railwayvids" / "zones"
SCORED = {"on_track_full": "on_track", "on_track_partial": "on_track", "on_track_slow_long": "on_track",
          "near_foul_zone": "too_close", "near_exit_side": "too_close",
          "near_behind_stop_line": "safe", "moving_normal": "safe", "moving_slow_or_brief_stop": "safe",
          "moving_cross_road": "safe"}
W, H = 640, 360

TASK = """Task: decide whether a vehicle stops ON or TOO CLOSE TO the railway tracks.
Definitions:
- "on_track": a vehicle comes to a complete stop with any part of it over the railway tracks (the rails) and stays there for more than 3 seconds.
- "too_close": a vehicle stops very close to the tracks (past the stop line, roughly within one car length of the rails) but no part of it is over the rails.
- "safe": vehicles cross normally without stopping on or next to the tracks, or they stop well before the tracks (behind the stop line), or they stop on a different road.
Reply with JSON only, no other text:
{"label": "on_track" | "too_close" | "safe", "stopped_vehicle": true | false, "vehicle_over_rails": true | false, "confidence": 0.0-1.0, "reason": "one short sentence"}"""

INTRO = ("You are monitoring a fixed traffic camera at a railway grade crossing, where a road crosses railway "
         "tracks. You are given {n} frames from one video segment, in time order, spanning {span:.0f} seconds "
         "(frame times: {times}).")
ROI_NOTE = ("In every frame the railway track area (the danger zone) is shaded RED with a red outline. "
            "\"on_track\" means a stopped vehicle overlaps the red area; \"too_close\" means it stops just outside "
            "the red area, right next to it.")


def prompt(cond: str, n: int, times: list[float]) -> str:
    head = INTRO.format(n=n, span=times[-1] - times[0], times=", ".join(f"{t:.1f}s" for t in times))
    return f"{head}\n{ROI_NOTE}\n\n{TASK}" if cond == "B" else f"{head}\n\n{TASK}"


def zone_poly(rec: str) -> np.ndarray:
    v = json.loads((ZONES / f"{rec}.json").read_text())["vertices"]
    return np.round(np.asarray(v, np.float32) * (W / 1280.0)).astype(np.int32)


def sample_frames(row: dict, n: int) -> tuple[list[np.ndarray], list[float]]:
    """n frames evenly over the labelled event (inside the padded clip)."""
    cap = cv2.VideoCapture(str(DS / row["clip_file"]))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    if row["source"] == "original_clip":
        a, b = 0.3, dur - 0.3
    else:
        off = float(row["clip_start_s"])
        a = max(0.0, float(row["event_start_s"]) - off)
        b = min(dur - 0.1, float(row["event_end_s"]) - off)
    frames, times = [], []
    for t in np.linspace(a, b, n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, f = cap.read()
        if ok:
            frames.append(cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA))
            times.append(float(t - a))
    return frames, times


def highlight(frame: np.ndarray, poly: np.ndarray) -> np.ndarray:
    over = frame.copy()
    cv2.fillPoly(over, [poly], (0, 0, 255))
    out = cv2.addWeighted(over, 0.35, frame, 0.65, 0)
    cv2.polylines(out, [poly], True, (0, 0, 255), 2, cv2.LINE_AA)
    return out


def parse(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {"label": None, "parse_error": True}
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        lab = re.search(r'"label"\s*:\s*"(\w+)"', m.group(0))
        return {"label": lab.group(1) if lab else None, "parse_error": True}
    lab = str(d.get("label", "")).strip().lower().replace(" ", "_")
    d["label"] = lab if lab in ("on_track", "too_close", "safe") else None
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen3-VL-8B-Instruct-4bit")
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--conditions", nargs="+", default=["A", "B"])
    args = ap.parse_args()

    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template

    out_dir = ROOT / "data" / "vlm_runs" / args.model.split("/")[-1]
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "results.jsonl"
    done = set()
    if res_path.exists():
        for line in res_path.read_text().splitlines():
            r = json.loads(line); done.add((r["segment_id"], r["condition"]))

    rows = [r for r in csv.DictReader(open(DS / "annotations" / "segments.csv")) if r["sublabel"] in SCORED]
    rows = rows[: args.limit] if args.limit else rows
    model, processor = load(args.model)
    print(f"{len(rows)} segments x {args.conditions} with {args.model}", flush=True)
    with open(res_path, "a") as fout:
        for i, row in enumerate(rows):
            frames, times = None, None
            for cond in args.conditions:                       # A and B interleaved: partial runs stay comparable
                if (row["segment_id"], cond) in done:
                    continue
                if frames is None:
                    frames, times = sample_frames(row, args.frames)
                    poly = zone_poly(row["recording"])
                imgs = [highlight(f, poly) if cond == "B" else f for f in frames]
                fdir = out_dir / "frames" / cond / row["segment_id"]
                fdir.mkdir(parents=True, exist_ok=True)
                paths = []
                for k, im in enumerate(imgs):
                    p = fdir / f"{k}.jpg"; cv2.imwrite(str(p), im, [cv2.IMWRITE_JPEG_QUALITY, 90]); paths.append(str(p))
                text = prompt(cond, len(paths), times)
                formatted = apply_chat_template(processor, model.config, text, num_images=len(paths))
                tic = time.perf_counter()
                gen = generate(model, processor, formatted, image=paths, max_tokens=200, temperature=0.0, verbose=False)
                dt = time.perf_counter() - tic
                raw = gen.text if hasattr(gen, "text") else str(gen)
                rec = {"segment_id": row["segment_id"], "condition": cond, "truth": SCORED[row["sublabel"]],
                       "sublabel": row["sublabel"], "site": row["site"], "recording": row["recording"],
                       "lighting": row["lighting"], "tags": row["tags"], "source": row["source"],
                       "frame_times": [round(t, 2) for t in times], "seconds": round(dt, 2),
                       "prompt_tokens": getattr(gen, "prompt_tokens", None), "raw": raw, **parse(raw)}
                fout.write(json.dumps(rec) + "\n"); fout.flush()
            if (i + 1) % 10 == 0:
                print(f"{i + 1}/{len(rows)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
