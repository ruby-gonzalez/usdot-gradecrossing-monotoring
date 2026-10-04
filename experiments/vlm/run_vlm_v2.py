"""E10: VLM prompt variants. Same model, frames and clips as E9 (condition A, no zone overlay).

  T   tight wording: "safe" first and the default; "too_close" = stopped, bumper past the stop line,
      within ~1-3 m of the nearest rail; "on_track" = stopped with any part over / between the rails
  V   per-vehicle: one YOLO-detected vehicle is boxed and numbered "1" in the frames; the question
      is about vehicle 1 only (original E9 definitions, rephrased for one vehicle)
  TV  both: tight wording about vehicle 1

Vehicle 1 = from YOLO11n detections of the full recording (data/railwayvids_work/yolo_full), among
vehicles within 2 box-heights of the rail band: one that stood still >= 2 s, closest to the band,
else the one near the band the longest; if no vehicle comes near the band, the closest vehicle. Its box is drawn in each frame at its detected position at
that moment (nothing drawn while it is not visible). If YOLO found no vehicle, the clip falls back
to the whole-scene prompt of the same wording family (V -> E9 prompt A, TV -> T) and is flagged.

    .venv-vlm/bin/python experiments/vlm/run_vlm_v2.py --variants T V TV
Outputs: data/vlm_runs/<model>/results_v2.jsonl (+ frames/<variant>/...)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT))
from run_vlm import DS, INTRO, SCORED, TASK, H, W, parse  # noqa: E402
from pipelines.common.geometry import StationaryClusters, Zone  # noqa: E402

YOLO_FULL = ROOT / "data" / "railwayvids_work" / "yolo_full"
ZONES = ROOT / "experiments" / "railwayvids" / "zones"

TASK_TIGHT = """Task: decide whether any vehicle is stopped ON or TOO CLOSE TO the railway tracks.
Answer "safe" unless you are sure that one of the other two definitions applies.
Definitions:
- "safe" (default): traffic moves across the tracks without stopping on them; vehicles waiting at or behind the stop line; vehicles stopped on another road; vehicles that only slow down briefly.
- "too_close": a vehicle is stopped (it does not move across the frames) with its front or rear bumper past the stop line and within a few metres (about 1-3 m) of the nearest rail, but no part of it is over a rail.
- "on_track": a vehicle is stopped (it does not move across the frames) with any part of it directly over a rail or between the rails, for more than 3 seconds.
Reply with JSON only, no other text:
{"label": "safe" | "too_close" | "on_track", "stopped_vehicle": true | false, "vehicle_over_rails": true | false, "confidence": 0.0-1.0, "reason": "one short sentence"}"""

BOX_NOTE = ("One vehicle is marked with a GREEN box labelled \"1\" in the frames where it is visible. "
            "Judge ONLY vehicle 1 and ignore all other vehicles.")

TASK_VEHICLE = """Task: decide whether vehicle 1 stops ON or TOO CLOSE TO the railway tracks.
Definitions:
- "on_track": vehicle 1 comes to a complete stop with any part of it over the railway tracks (the rails) and stays there for more than 3 seconds.
- "too_close": vehicle 1 stops very close to the tracks (past the stop line, roughly within one car length of the rails) but no part of it is over the rails.
- "safe": vehicle 1 crosses normally without stopping on or next to the tracks, or it stops well before the tracks (behind the stop line), or it stops on a different road.
Reply with JSON only, no other text:
{"label": "on_track" | "too_close" | "safe", "stopped_vehicle": true | false, "vehicle_over_rails": true | false, "confidence": 0.0-1.0, "reason": "one short sentence"}"""

TASK_VEHICLE_TIGHT = """Task: decide whether vehicle 1 is stopped ON or TOO CLOSE TO the railway tracks.
Answer "safe" unless you are sure that one of the other two definitions applies to vehicle 1.
Definitions:
- "safe" (default): vehicle 1 moves across the tracks without stopping on them; it waits at or behind the stop line; it is stopped on another road; it only slows down briefly.
- "too_close": vehicle 1 is stopped (it does not move across the frames) with its front or rear bumper past the stop line and within a few metres (about 1-3 m) of the nearest rail, but no part of it is over a rail.
- "on_track": vehicle 1 is stopped (it does not move across the frames) with any part of it directly over a rail or between the rails, for more than 3 seconds.
Reply with JSON only, no other text:
{"label": "safe" | "too_close" | "on_track", "stopped_vehicle": true | false, "vehicle_over_rails": true | false, "confidence": 0.0-1.0, "reason": "one short sentence"}"""


def build_prompt(variant: str, n: int, times: list[float], boxed: bool) -> str:
    head = INTRO.format(n=n, span=times[-1] - times[0], times=", ".join(f"{t:.1f}s" for t in times))
    if variant == "T" or (variant == "TV" and not boxed):
        return f"{head}\n\n{TASK_TIGHT}"
    if variant == "V" and not boxed:
        return f"{head}\n\n{TASK}"
    return f"{head}\n{BOX_NOTE}\n\n{TASK_VEHICLE if variant == 'V' else TASK_VEHICLE_TIGHT}"


def event_window(row: dict, cap) -> tuple[float, float, float]:
    """(a, b, offset): event span in clip time and the clip's start in recording time."""
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    off = float(row["clip_start_s"])
    if row["source"] == "original_clip":
        return 0.3, dur - 0.3, off
    return max(0.0, float(row["event_start_s"]) - off), min(dur - 0.1, float(row["event_end_s"]) - off), off


def pick_vehicle(rec: str, t0: float, t1: float, near: float = 2.0) -> dict | None:
    """Vehicle 1 in recording time [t0, t1], the one a detector-triggered system would ask about:
    among vehicles whose footprint is within `near` box-heights of the rail band, a stationary one
    (>= 2 s) closest to the band, else the one near the band the longest; if no vehicle comes near
    the band, the vehicle closest to it."""
    frames = json.loads((YOLO_FULL / f"{rec}.json").read_text())["frames"]
    zone = Zone.load(ZONES / f"{rec}.json", (1280, 720))
    sc = StationaryClusters()
    for fr in frames:
        if t0 - 1.0 <= fr["t"] <= t1 + 1.0:
            sc.update(fr["t"], fr["boxes"])
    clusters = [c for c in sc.finish() if c.boxes]
    if not clusters:
        return None
    cand = []
    for c in clusters:
        ov, dist = zone.relation(np.median(np.stack(c.boxes), axis=0))
        cand.append({"cluster": c, "dur": c.last - c.start, "overlap": ov, "dist": 0.0 if ov >= 0.05 else dist})
    close = [c for c in cand if c["dist"] <= near]
    stat = [c for c in close if c["dur"] >= 2.0]
    if stat:
        best = min(stat, key=lambda c: (c["dist"], -c["dur"]))
    elif close:
        best = max(close, key=lambda c: c["dur"])
    else:
        best = min(cand, key=lambda c: c["dist"])
    best["stationary"] = best["dur"] >= 2.0
    return best


def draw_box(frame: np.ndarray, box) -> np.ndarray:
    out = frame.copy()
    x1, y1, x2, y2 = (int(round(v * (W / 1280.0))) for v in box)
    cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.rectangle(out, (x1, max(0, y1 - 16)), (x1 + 14, max(16, y1)), (0, 255, 0), -1)
    cv2.putText(out, "1", (x1 + 3, max(13, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen3-VL-8B-Instruct-4bit")
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--variants", nargs="+", default=["T", "V", "TV"])
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template

    out_dir = ROOT / "data" / "vlm_runs" / args.model.split("/")[-1]
    res_path = out_dir / "results_v2.jsonl"
    done = set()
    if res_path.exists():
        for line in res_path.read_text().splitlines():
            r = json.loads(line); done.add((r["segment_id"], r["condition"]))
    rows = [r for r in csv.DictReader(open(DS / "annotations" / "segments.csv")) if r["sublabel"] in SCORED]
    rows = rows[: args.limit] if args.limit else rows
    model, processor = load(args.model)
    with open(res_path, "a") as fout:
        for variant in args.variants:                         # one variant at a time, as requested
            print(f"variant {variant}: {len(rows)} segments", flush=True)
            for i, row in enumerate(rows):
                if (row["segment_id"], variant) in done:
                    continue
                cap = cv2.VideoCapture(str(DS / row["clip_file"]))
                fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                a, b, off = event_window(row, cap)
                vehicle = pick_vehicle(row["recording"], off + a, off + b) if variant in ("V", "TV") else None
                frames, times = [], []
                for t in np.linspace(a, b, args.frames):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
                    ok, f = cap.read()
                    if not ok:
                        continue
                    f = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)
                    if vehicle is not None:
                        c = vehicle["cluster"]
                        k = int(np.argmin([abs(tt - (off + t)) for tt in c.times]))
                        if abs(c.times[k] - (off + t)) <= 0.6:
                            f = draw_box(f, c.boxes[k])
                    frames.append(f); times.append(float(t - a))
                fdir = out_dir / "frames" / variant / row["segment_id"]
                fdir.mkdir(parents=True, exist_ok=True)
                paths = []
                for k, im in enumerate(frames):
                    p = fdir / f"{k}.jpg"; cv2.imwrite(str(p), im, [cv2.IMWRITE_JPEG_QUALITY, 90]); paths.append(str(p))
                boxed = vehicle is not None
                text = build_prompt(variant, len(paths), times, boxed)
                formatted = apply_chat_template(processor, model.config, text, num_images=len(paths))
                tic = time.perf_counter()
                gen = generate(model, processor, formatted, image=paths, max_tokens=200, temperature=0.0, verbose=False)
                raw = gen.text if hasattr(gen, "text") else str(gen)
                rec = {"segment_id": row["segment_id"], "condition": variant, "truth": SCORED[row["sublabel"]],
                       "sublabel": row["sublabel"], "site": row["site"], "recording": row["recording"],
                       "lighting": row["lighting"], "tags": row["tags"], "source": row["source"],
                       "boxed": boxed, "vehicle": None if not boxed else {
                           "stationary": vehicle["stationary"], "stationary_s": round(vehicle["dur"], 1),
                           "footprint_overlap": round(vehicle["overlap"], 3), "footprint_dist": round(vehicle["dist"], 3)},
                       "frame_times": [round(t, 2) for t in times], "seconds": round(time.perf_counter() - tic, 2),
                       "raw": raw, **parse(raw)}
                fout.write(json.dumps(rec) + "\n"); fout.flush()
                if (i + 1) % 25 == 0:
                    print(f"  {variant} {i + 1}/{len(rows)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
