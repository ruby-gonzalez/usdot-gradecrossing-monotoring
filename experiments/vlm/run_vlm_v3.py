"""E21: richer VLM inputs. Same model, clips and frame times as E9/E10 (6 frames over each labelled event,
times given in the prompt), five new input styles:

  BX    full scene (640x360) with every YOLO vehicle near the zone boxed and numbered (same number across frames;
        1 = the E10 "vehicle 1"); the prompt lists the zone polygon and, per frame, each vehicle's class and box
  CR    close-up: a full-resolution crop around vehicle 1 and the nearby rails (same window in all frames, longer
        side 640 px), zone outlined, vehicle 1 boxed; E10 per-vehicle question
  CRBX  the crops, every vehicle in the crop boxed and numbered, coordinates (crop pixels) + zone polygon in the prompt
  FACT  full scene with vehicle 1 boxed + our measured facts (seconds standing still, footprint overlap with the rail
        zone, distance in box-heights, the geometry rule's verdict); the VLM judges and explains, and may disagree
  SUBQ  the crops; three yes/no questions (does vehicle 1 move? any part over a rail? past the stop line?); the label
        is derived by a fixed rule: moves -> safe; else over a rail -> on_track; else past the stop line -> too_close;
        else safe

Model: Qwen3-VL-8B-Instruct 4-bit (MLX, local), greedy decoding. Vehicles from the E8 YOLO11n detections.

    .venv-vlm/bin/python experiments/vlm/run_vlm_v3.py --variants BX CR CRBX FACT SUBQ [--pilot]
Outputs: data/vlm_runs/<model>/results_v3.jsonl (+ frames/<variant>/<segment>/)
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT))
from run_vlm import DS, INTRO, SCORED, H, W  # noqa: E402
from run_vlm_v2 import event_window, pick_vehicle  # noqa: E402
from pipelines.common.geometry import StationaryClusters, Zone  # noqa: E402

YOLO_FULL = ROOT / "data" / "railwayvids_work" / "yolo_full"
ZONES = ROOT / "experiments" / "railwayvids" / "zones"
JSON_LABEL = '{"label": "on_track" | "too_close" | "safe", "vehicle": <number or null>, "stopped": true | false, "over_rails": true | false, "reason": "one or two sentences"}'

DEFS = """Definitions:
- "on_track": a vehicle comes to a complete stop with any part of it over the railway tracks (the rails) and stays there for more than 3 seconds.
- "too_close": a vehicle stops very close to the tracks (past the stop line, roughly within one car length of the rails) but no part of it is over the rails.
- "safe": vehicles cross normally without stopping on or next to the tracks, or they stop well before the tracks (behind the stop line), or they stop on a different road."""


def fmt_times(times):
    return ", ".join(f"{t:.1f}s" for t in times)


def head(n, times, what="frames from one video segment"):
    return (f"You are monitoring a fixed traffic camera at a railway grade crossing, where a road crosses railway tracks. "
            f"You are given {n} {what}, in time order, spanning {times[-1] - times[0]:.0f} seconds (frame times: {fmt_times(times)}).")


def frame_boxes(rec, t0, t1, zone, vehicle1, near=2.0, max_n=8):
    """Per sampled time: the YOLO vehicle boxes near the zone, each with a number that stays with the same vehicle
    (its ID-free stationary group); the group of the E10 vehicle 1 is number 1."""
    frames = [fr for fr in json.loads((YOLO_FULL / f"{rec}.json").read_text())["frames"] if t0 - 1.0 <= fr["t"] <= t1 + 1.0]
    sc = StationaryClusters()
    for fr in frames:
        sc.update(fr["t"], fr["boxes"])
    owner = {}
    for gi, c in enumerate(sc.finish()):
        for tt, bb in zip(c.times, c.boxes):
            owner[(round(tt, 2), tuple(np.round(bb, 1)))] = gi
    v1 = vehicle1["cluster"] if vehicle1 else None
    v1_keys = {(round(tt, 2), tuple(np.round(bb, 1))) for tt, bb in zip(v1.times, v1.boxes)} if v1 is not None else set()
    numbers, nxt = {}, [2]

    def at(t):
        if not frames:
            return []
        fr = min(frames, key=lambda f: abs(f["t"] - t))
        if abs(fr["t"] - t) > 0.25:
            return []
        out = []
        kept = []
        for x1, y1, x2, y2, cls, conf in sorted(fr["boxes"], key=lambda bx: -bx[5]):     # drop car/truck duplicates
            if cls == "person" or any(_iou((x1, y1, x2, y2), k) > 0.7 for k in kept):
                continue
            kept.append((x1, y1, x2, y2))
            b = np.array([x1, y1, x2, y2], np.float32)
            ov, dist = zone.relation(b)
            k = (round(fr["t"], 2), tuple(np.round(b, 1)))
            is_v1 = k in v1_keys
            if not is_v1 and ov < 0.05 and dist > near:
                continue
            g = owner.get(k)
            if is_v1:
                num = 1
            else:
                if g not in numbers:
                    numbers[g] = nxt[0]; nxt[0] += 1
                num = numbers[g]
            out.append((num, b, cls))
        out.sort(key=lambda x: x[0])
        return out[:max_n]
    return at


def _iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return inter / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def box_at(c, t, tol=0.6):
    k = int(np.argmin([abs(tt - t) for tt in c.times]))
    return c.boxes[k] if abs(c.times[k] - t) <= tol else None


def cls_at(c, t):
    k = int(np.argmin([abs(tt - t) for tt in c.times]))
    return c.labels[k] if hasattr(c, "labels") and c.labels else "vehicle"


def draw_numbered(img, box, num, color=(0, 255, 0)):
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    lab = str(num)
    cv2.rectangle(img, (x1, max(0, y1 - 16)), (x1 + 10 + 8 * len(lab), max(16, y1)), color, -1)
    cv2.putText(img, lab, (x1 + 3, max(13, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)


def crop_window(vehicle1, poly_full):
    """Fixed full-resolution crop around vehicle 1's median box (padded) that also reaches the nearest rails."""
    b = np.median(np.stack(vehicle1["cluster"].boxes), axis=0)
    x1, y1, x2, y2 = b; bw, bh = x2 - x1, y2 - y1
    cx1, cy1, cx2, cy2 = x1 - 0.6 * bw, y1 - 0.8 * bh, x2 + 0.6 * bw, y2 + 0.8 * bh
    m = np.zeros((720, 1280), np.uint8); cv2.fillPoly(m, [poly_full.astype(np.int32)], 1)
    ys, xs = np.nonzero(m)
    if len(xs):                                    # extend towards the closest zone pixel
        cx, cy = (x1 + x2) / 2, y2
        j = int(np.argmin((xs - cx) ** 2 + (ys - cy) ** 2))
        cx1, cy1, cx2, cy2 = min(cx1, xs[j] - 40), min(cy1, ys[j] - 40), max(cx2, xs[j] + 40), max(cy2, ys[j] + 40)
    w, h = cx2 - cx1, cy2 - cy1
    if w / h > 16 / 9:                             # keep a 16:9-ish window
        d = (w * 9 / 16 - h) / 2; cy1, cy2 = cy1 - d, cy2 + d
    else:
        d = (h * 16 / 9 - w) / 2; cx1, cx2 = cx1 - d, cx2 + d
    w, h = max(cx2 - cx1, 320), max(cy2 - cy1, 180)
    cx1 = float(np.clip(cx1, 0, 1280 - min(w, 1280))); cy1 = float(np.clip(cy1, 0, 720 - min(h, 720)))
    return int(cx1), int(cy1), int(min(1280, cx1 + w)), int(min(720, cy1 + h))


def parse(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {"parse_error": True}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        out = {"parse_error": True}
        for k in ("label", "moves", "over_rail", "past_stop_line"):
            mm = re.search(rf'"{k}"\s*:\s*"?(\w+)"?', m.group(0))
            if mm:
                out[k] = mm.group(1)
        return out


def yes(v):
    return v is True or (isinstance(v, str) and v.lower() in ("true", "yes"))


def build(variant, row, cap, a, b, off, n):
    rec = row["recording"]
    zone = Zone.load(ZONES / f"{rec}.json", (1280, 720))
    poly = np.asarray(json.loads((ZONES / f"{rec}.json").read_text())["vertices"], np.float32)
    v1 = pick_vehicle(rec, off + a, off + b)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    times_clip = list(np.linspace(a, b, n))
    raw_frames = []
    for t in times_clip:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps)); ok, f = cap.read()
        if ok:
            raw_frames.append((float(t), f))
    times = [t - a for t, _ in raw_frames]
    if variant in ("BX", "CRBX"):
        at = frame_boxes(rec, off + a, off + b, zone, v1)
    else:
        at = lambda t: ([(1, box_at(v1["cluster"], t), "vehicle")] if v1 is not None and box_at(v1["cluster"], t) is not None else [])
    crop = crop_window(v1, poly) if (v1 and variant in ("CR", "CRBX", "SUBQ")) else None
    imgs, lines = [], []
    if crop:
        cx1, cy1, cx2, cy2 = crop; s = 640 / max(cx2 - cx1, (cy2 - cy1) * 16 / 9)
        size = (int(round((cx2 - cx1) * s)), int(round((cy2 - cy1) * s)))
        tf = lambda p: np.column_stack([(p[:, 0] - cx1) * s, (p[:, 1] - cy1) * s])
    else:
        s = W / 1280.0; size = (W, H)
        tf = lambda p: p * s
    zpoly = tf(poly)
    for (t, f), tt in zip(raw_frames, times):
        img = f[cy1:cy2, cx1:cx2] if crop else f
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA if (crop is None or s < 1) else cv2.INTER_CUBIC)
        cv2.polylines(img, [np.round(zpoly).astype(np.int32)], True, (0, 0, 255) if crop else (0, 0, 255), 2, cv2.LINE_AA) if variant in ("BX", "CR", "CRBX", "SUBQ") else None
        desc = []
        for k, bx, cls in at(off + t):
            q = tf(np.array([[bx[0], bx[1]], [bx[2], bx[3]]], np.float32)).ravel()
            if crop and (q[2] < 0 or q[0] > size[0] or q[3] < 0 or q[1] > size[1]):
                continue
            q = np.clip(q, 0, [size[0], size[1], size[0], size[1]])
            if q[2] - q[0] < 6 or q[3] - q[1] < 6:              # sliver left after clipping to the crop
                continue
            draw_numbered(img, q, k)
            desc.append(f"vehicle {k} ({cls}): box ({q[0]:.0f}, {q[1]:.0f}, {q[2]:.0f}, {q[3]:.0f})")
        imgs.append(img)
        lines.append(f"  frame at {tt:.1f}s: " + ("; ".join(desc) if desc else "no vehicle boxes"))
    zone_txt = ", ".join(f"({x:.0f}, {y:.0f})" for x, y in zpoly)
    if variant == "BX":
        text = (head(len(imgs), times) + f"\nEach image is {size[0]}x{size[1]} pixels, x to the right and y downwards from the top-left corner. "
                f"The railway track area (danger zone) is outlined in RED; its polygon vertices are: {zone_txt}.\n"
                "A detector found the vehicles near the tracks; each is drawn as a GREEN box with a number, and the same number is the "
                "same vehicle in every frame. Box coordinates are (x_left, y_top, x_right, y_bottom); a vehicle touches the road near "
                "the bottom edge of its box.\n" + "\n".join(lines) +
                f"\n\nTask: decide whether any vehicle stops ON or TOO CLOSE TO the railway tracks. Use both the images and the "
                f"coordinates: compare where each vehicle's box bottom lies with the red polygon, and whether its box stays in the same "
                f"place across the frame times.\n{DEFS}\nReply with JSON only, no other text:\n{JSON_LABEL}")
    elif variant == "CR":
        text = (head(len(imgs), times, "close-up crops of the same region of the camera view") +
                "\nThe railway track area (danger zone) is outlined in RED. One vehicle is marked with a GREEN box labelled \"1\". Judge "
                f"ONLY vehicle 1.\n\nTask: decide whether vehicle 1 stops ON or TOO CLOSE TO the railway tracks.\n{DEFS.replace('a vehicle', 'vehicle 1')}"
                f"\nReply with JSON only, no other text:\n{JSON_LABEL}")
    elif variant == "CRBX":
        text = (head(len(imgs), times, "close-up crops of the same region of the camera view") +
                f"\nEach crop is {size[0]}x{size[1]} pixels, x to the right and y downwards from the top-left corner. The railway track "
                f"area (danger zone) is outlined in RED; in crop pixels its polygon vertices are: {zone_txt} (vertices outside the crop "
                "are allowed). Vehicles are drawn as GREEN numbered boxes, the same number being the same vehicle in every frame; vehicle 1 "
                "is the one the system is asking about. Box coordinates are (x_left, y_top, x_right, y_bottom); a vehicle touches the road "
                "near the bottom edge of its box.\n" + "\n".join(lines) +
                f"\n\nTask: decide whether vehicle 1 stops ON or TOO CLOSE TO the railway tracks, using the images and the coordinates."
                f"\n{DEFS.replace('a vehicle', 'vehicle 1')}\nReply with JSON only, no other text:\n{JSON_LABEL}")
    elif variant == "FACT":
        if v1:
            verdict = "on the tracks" if v1["overlap"] >= 0.05 else ("too close to the tracks" if v1["dist"] <= 0.75 else "not near the tracks")
            facts = (f"Measurements from the automatic system for vehicle 1 (GREEN box labelled \"1\"): it stood still for "
                     f"{v1['dur']:.1f} s; the bottom quarter of its box (where it touches the road) overlaps the railway track area by "
                     f"{100 * v1['overlap']:.0f}%; its distance to the track area is {v1['dist']:.2f} box-heights. The system's geometry rule "
                     f"(stopped >= 3 s, and overlap >= 5% = on the tracks, or within 0.75 box-heights = too close) therefore says: "
                     f"{'stopped ' if v1['dur'] >= 3 else 'not stopped long enough, '}{verdict}.")
        else:
            facts = "The automatic system found no vehicle near the tracks in this segment."
        text = (head(len(imgs), times) + "\n" + facts + "\nThe measurements can be wrong (for example when a vehicle is close to the "
                "camera or partly hidden). Look at the frames, decide, and explain; disagree with the system if the images show otherwise."
                f"\n\nTask: decide whether vehicle 1 stops ON or TOO CLOSE TO the railway tracks.\n{DEFS.replace('a vehicle', 'vehicle 1')}"
                f"\nReply with JSON only, no other text:\n" + '{"label": "on_track" | "too_close" | "safe", "agree_with_system": true | false, '
                '"stopped": true | false, "over_rails": true | false, "reason": "one or two sentences"}')
    else:  # SUBQ
        text = (head(len(imgs), times, "close-up crops of the same region of the camera view") +
                "\nThe railway track area is outlined in RED. One vehicle is marked with a GREEN box labelled \"1\". Look only at vehicle 1 "
                "and answer three separate questions:\n"
                "1. moves: does vehicle 1 change position between the frames (true), or does it stay in the same place in most frames (false)?\n"
                "2. over_rail: in any frame, is any part of vehicle 1 directly over a rail or between the rails?\n"
                "3. past_stop_line: is vehicle 1's front or rear past the white stop line (the line where cars should wait before the tracks)?\n"
                "Reply with JSON only, no other text:\n"
                '{"moves": true | false, "over_rail": true | false, "past_stop_line": true | false, "reason": "one or two sentences"}')
    meta = {"vehicle1": None if not v1 else {"stationary_s": round(v1["dur"], 1), "overlap": round(v1["overlap"], 3), "dist": round(v1["dist"], 3)},
            "crop": crop, "image_size": size}
    return imgs, times, text, meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen3-VL-8B-Instruct-4bit")
    ap.add_argument("--variants", nargs="+", default=["BX", "CR", "CRBX", "FACT", "SUBQ"])
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--pilot", action="store_true", help="4 on-track, 4 too-close, 4 safe clips")
    ap.add_argument("--out", default="results_v3.jsonl")
    args = ap.parse_args()
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    out_dir = ROOT / "data" / "vlm_runs" / args.model.split("/")[-1]
    res_path = out_dir / args.out
    done = set()
    if res_path.exists():
        for line in res_path.read_text().splitlines():
            r = json.loads(line); done.add((r["segment_id"], r["condition"]))
    rows = [r for r in csv.DictReader(open(DS / "annotations" / "segments.csv")) if r["sublabel"] in SCORED]
    if args.pilot:
        rng = np.random.default_rng(1); pick = []
        for c in ("on_track", "too_close", "safe"):
            g = [r for r in rows if SCORED[r["sublabel"]] == c]
            pick += [g[i] for i in rng.choice(len(g), 4, replace=False)]
        rows = pick
    model, processor = load(args.model)
    with open(res_path, "a") as fout:
        for variant in args.variants:
            print(f"variant {variant}: {len(rows)} segments", flush=True)
            for i, row in enumerate(rows):
                if (row["segment_id"], variant) in done:
                    continue
                cap = cv2.VideoCapture(str(DS / row["clip_file"]))
                a, b, off = event_window(row, cap)
                imgs, times, text, meta = build(variant, row, cap, a, b, off, args.frames)
                fdir = out_dir / "frames" / f"v3_{variant}" / row["segment_id"]
                fdir.mkdir(parents=True, exist_ok=True)
                paths = []
                for k, im in enumerate(imgs):
                    p = fdir / f"{k}.jpg"; cv2.imwrite(str(p), im, [cv2.IMWRITE_JPEG_QUALITY, 92]); paths.append(str(p))
                formatted = apply_chat_template(processor, model.config, text, num_images=len(paths))
                tic = time.perf_counter()
                gen = generate(model, processor, formatted, image=paths, max_tokens=220, temperature=0.0, verbose=False)
                raw = gen.text if hasattr(gen, "text") else str(gen)
                ans = parse(raw)
                if variant == "SUBQ":
                    ans["label"] = ("safe" if yes(ans.get("moves")) else "on_track" if yes(ans.get("over_rail"))
                                    else "too_close" if yes(ans.get("past_stop_line")) else "safe") if not ans.get("parse_error") or "moves" in ans else None
                rec = {"segment_id": row["segment_id"], "condition": variant, "truth": SCORED[row["sublabel"]], "sublabel": row["sublabel"],
                       "site": row["site"], "recording": row["recording"], "lighting": row["lighting"], "tags": row["tags"],
                       "frame_times": [round(t, 2) for t in times], "prompt": text, "seconds": round(time.perf_counter() - tic, 2),
                       "raw": raw, **meta, **ans}
                fout.write(json.dumps(rec, default=str) + "\n"); fout.flush()
                if (i + 1) % 25 == 0:
                    print(f"  {variant} {i + 1}/{len(rows)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
