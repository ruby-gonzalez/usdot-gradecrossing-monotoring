"""E38: is the vehicle standing still? Optical flow instead of (or next to) E8's box-overlap check.

E8 calls a vehicle stopped when its YOLO box keeps overlapping its first position (IoU >= 0.5) for 3 s. The error audit
found stops missed because the box flickers or the car creeps. Here stillness comes from the pixels:
  frames   the 5-per-second frames YOLO used (every 5th of 25 fps), re-encoded at 640x360 (data/flow/v5/<rec>.mp4) so the
           Mac and the Colab GPU read exactly the same frames
  flow     dense optical flow between consecutive 5-fps frames (0.2 s apart): Farneback (OpenCV, Mac CPU) or RAFT-large
           (torchvision, Colab GPU). farneback_short: Farneback between each YOLO frame and the video frame just before
           it (0.04 s apart; copies in data/flow/v5pairs/), because 0.2 s turned out too long for Farneback
  camera   the median flow of the pixels outside every vehicle box is the camera's own motion (shake) and is subtracted
  per box  the 75th percentile of the residual flow speed inside the box (inner 80%), in box-heights per second;
           smoothed with the median over 1 s (5 frames)
Stop finders, all followed by E8's footprint rule (bottom quarter of the median box; on if >= 5% in the rail zone, too
close if within 0.75 box-heights) and E8's scoring (v4 labels, 3.8 h):
  box (E8)          clusters of boxes overlapping their first position (IoU >= 0.5) for >= 3 s
  flow              a tracker that follows the box frame to frame (IoU >= 0.3 with its last box, gaps <= 1 s); the vehicle
                    is still while its smoothed flow is below tau box-heights/s; still for >= 3 s = stop
  E8 or flow        an alarm if either finds a stop
  E8 and flow       E8 stops kept only if the flow says still for at least half of their frames
tau = 0.05 / 0.1 / 0.2 box-heights per second (a car creeping at 1 km/h moves about 0.2 car-heights per second).

    .venv-vjepa/bin/python experiments/railwayvids/geometry/flow_stillness.py --video REC        # 5-fps copy
    .venv-vjepa/bin/python experiments/railwayvids/geometry/flow_stillness.py --flow farneback REC
    python flow_stillness.py --flow raft REC   (on a GPU; see experiments/railwayvids/geometry/run_flow_colab.sh)
    .venv-vjepa/bin/python experiments/railwayvids/geometry/flow_stillness.py --score
Writes data/flow/<method>/<rec>.json and flow_results.md
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2] if len(HERE.parents) > 2 else HERE
ARGS = list(sys.argv[1:]); sys.argv = [sys.argv[0]]
OUT = Path(os.environ.get("FLOW_OUT", ROOT / "data" / "flow"))
YOLO = Path(os.environ.get("FLOW_YOLO", ROOT / "data" / "railwayvids_work" / "yolo_full"))
TAUS = (0.05, 0.1, 0.2)
SCALE = 2.0 * 5.0              # 640 -> 1280 px, and per 0.2 s -> per second


def make_video(rec):
    import imageio_ffmpeg
    site, name = rec.split("_", 1)
    src = ROOT / "data" / "railwayvids" / site / "unclipped" / f"{name}.MP4"
    dst = OUT / "v5" / f"{rec}.mp4"; dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(src),
                    "-vf", "select=not(mod(n\\,5)),setpts=N/5/TB,scale=640:360", "-r", "5",
                    "-c:v", "libx264", "-crf", "22", "-preset", "veryfast", str(dst)], check=True)
    print(rec, f"{dst.stat().st_size / 1e6:.0f} MB", flush=True)


def make_pairs(rec):
    """frames 5k-1 and 5k of the 25-fps video (the frame before each YOLO frame, and the YOLO frame), 640x360"""
    import imageio_ffmpeg
    site, name = rec.split("_", 1)
    src = ROOT / "data" / "railwayvids" / site / "unclipped" / f"{name}.MP4"
    dst = OUT / "v5pairs" / f"{rec}.mp4"; dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(src),
                    "-vf", "select=eq(mod(n\\,5)\\,0)+eq(mod(n\\,5)\\,4),setpts=N/10/TB,scale=640:360", "-r", "10",
                    "-c:v", "libx264", "-crf", "22", "-preset", "veryfast", str(dst)], check=True)
    print(rec, "pairs", f"{dst.stat().st_size / 1e6:.0f} MB", flush=True)


def frames(rec, folder="v5"):
    cap = cv2.VideoCapture(str(OUT / folder / f"{rec}.mp4"))
    while True:
        ok, f = cap.read()
        if not ok:
            return
        yield f


def box_stats(flow, boxes, scale=SCALE):
    """flow (360, 640, 2) in 640-px units per 0.2 s; boxes in 1280x720 coords -> camera flow, per-box [p50, p75] speed
    (full-res px per second, camera motion removed)"""
    mask = np.ones(flow.shape[:2], bool)
    for x1, y1, x2, y2 in boxes:
        mask[max(0, int(y1 / 2) - 4):int(y2 / 2) + 4, max(0, int(x1 / 2) - 4):int(x2 / 2) + 4] = False
    g = np.median(flow[mask], axis=0) if mask.sum() > 500 else np.zeros(2)
    out = []
    for x1, y1, x2, y2 in boxes:
        w, h = (x2 - x1) / 2, (y2 - y1) / 2
        a, b = int(x1 / 2 + 0.1 * w), int(x2 / 2 - 0.1 * w); c, d = int(y1 / 2 + 0.1 * h), int(y2 / 2 - 0.1 * h)
        a, c = max(0, a), max(0, c); b, d = min(640, max(a + 1, b)), min(360, max(c + 1, d))
        sp = np.linalg.norm(flow[c:d, a:b].reshape(-1, 2) - g, axis=1) * scale
        out.append([round(float(np.median(sp)), 2), round(float(np.percentile(sp, 75)), 2)])
    return [round(float(v * scale), 2) for v in g], out


def run_flow(method, rec):
    fr = json.loads((YOLO / f"{rec}.json").read_text())["frames"]
    dst = OUT / method / f"{rec}.json"; dst.parent.mkdir(parents=True, exist_ok=True)
    res, prev, tic = [], None, time.perf_counter()
    if method == "raft":
        import torch
        from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
        model = raft_large(weights=Raft_Large_Weights.DEFAULT).cuda().eval()

        def tens(f):
            return torch.from_numpy(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().div(127.5).sub(1)
        imgs = list(frames(rec)); n = min(len(imgs), len(fr)); flows = [None]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for i in range(1, n, 16):
                j = min(n, i + 16)
                a = torch.stack([tens(imgs[k - 1]) for k in range(i, j)]).cuda(); b = torch.stack([tens(imgs[k]) for k in range(i, j)]).cuda()
                fl = model(a, b, num_flow_updates=12)[-1].float().permute(0, 2, 3, 1).cpu().numpy()
                flows += list(fl)
        for k in range(n):
            boxes = [b[:4] for b in fr[k]["boxes"]]
            g, st = box_stats(flows[k], boxes) if k > 0 else ([0, 0], [[np.nan, np.nan]] * len(boxes))
            res.append({"t": fr[k]["t"], "g": g, "b": st})
    elif method == "farneback_short":
        seq = list(frames(rec, "v5pairs"))          # f0, then (f5k-1, f5k) for k >= 1
        for k in range(len(fr)):
            boxes = [b[:4] for b in fr[k]["boxes"]]
            if k == 0 or 2 * k >= len(seq):
                g, st = [0, 0], [[np.nan, np.nan]] * len(boxes)
            else:
                a, b = (cv2.cvtColor(seq[i], cv2.COLOR_BGR2GRAY) for i in (2 * k - 1, 2 * k))
                flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 21, 3, 5, 1.1, 0)
                g, st = box_stats(flow, boxes, scale=2.0 * 25.0)
            res.append({"t": fr[k]["t"], "g": g, "b": st})
    else:
        for k, f in enumerate(frames(rec)):
            if k >= len(fr):
                break
            gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            boxes = [b[:4] for b in fr[k]["boxes"]]
            if prev is None:
                g, st = [0, 0], [[np.nan, np.nan]] * len(boxes)
            else:
                flow = cv2.calcOpticalFlowFarneback(prev, gray, None, 0.5, 3, 21, 3, 5, 1.1, 0)
                g, st = box_stats(flow, boxes)
            res.append({"t": fr[k]["t"], "g": g, "b": st}); prev = gray
    dst.write_text(json.dumps({"recording": rec, "method": method, "frames": res}).replace("NaN", "null"))
    print(rec, method, len(res), "frames", f"{time.perf_counter() - tic:.0f} s", flush=True)


# ------------------------------------------------------------------ scoring
def flow_tracks(rec, frames_yolo, fl, tau, stat=1):
    """stops from a frame-to-frame tracker + flow stillness: [(start, end, median box)]"""
    sys.path.insert(0, str(HERE))
    import error_audit as A
    active, done = [], []
    for fy, ff in zip(frames_yolo, fl):
        t = fy["t"]
        still_tr = [tr for tr in active if t - tr["t"][-1] <= 1.0]; done += [tr for tr in active if t - tr["t"][-1] > 1.0]; active = still_tr
        used = set()
        for k, (x1, y1, x2, y2, cls, conf) in enumerate(fy["boxes"]):
            if cls == "person":
                continue
            b = np.array([x1, y1, x2, y2]); s = ff["b"][k][stat] if k < len(ff["b"]) and ff["b"][k][stat] is not None else np.nan
            v = s / max(1.0, y2 - y1)
            best, bi = None, 0.3
            for tr in active:
                if id(tr) in used:
                    continue
                o = A.iou(tr["box"][-1], b)
                if o >= bi:
                    best, bi = tr, o
            if best is None:
                best = {"t": [], "box": [], "v": []}; active.append(best)
            used.add(id(best)); best["t"].append(t); best["box"].append(b); best["v"].append(v)
    done += active
    stops = []
    for tr in done:
        v = np.array(tr["v"], float); t = np.array(tr["t"])
        sm = np.array([np.nanmedian(v[max(0, i - 2):i + 3]) if np.isfinite(v[max(0, i - 2):i + 3]).any() else np.nan for i in range(len(v))])
        still = sm < tau
        i = 0
        while i < len(t):
            if not still[i]:
                i += 1; continue
            j = i
            while j + 1 < len(t) and still[j + 1] and t[j + 1] - t[j] <= 1.0:
                j += 1
            if t[j] - t[i] >= 3.0:
                stops.append((float(t[i]), float(t[j]), np.median(np.stack(tr["box"][i:j + 1]), axis=0)))
            i = j + 1
    return stops


def score() -> int:
    import csv
    os.environ.setdefault("RCS_DATASET", "railway_crossing_stops_v4")
    sys.path.insert(0, str(HERE))
    import error_audit as A
    import fix1_footprint as F1
    segs = []
    for s in csv.DictReader(open(A.DS / "annotations" / "segments.csv")):
        sub = s["sublabel"]
        cls = "on" if sub in A.ON else "close" if sub in A.CLOSE_SUB else "safe" if sub in A.SAFE else None
        segs.append({"recording": s["recording"], "site": s["site"], "cls": cls, "start": float(s["event_start_s"]), "end": float(s["event_end_s"])})
    recs = sorted(p.stem for p in YOLO.glob("*.json"))
    site_recs = {s: [r for r in recs if r.startswith(s)] for s in ("10th", "bicentennial")}
    hrs = {s: F1.HOURS * len(v) / len(recs) for s, v in site_recs.items()}
    fy = {r: json.loads((YOLO / f"{r}.json").read_text())["frames"] for r in recs}
    cl = {r: A.clusters(r, fy[r]) for r in recs}

    def e8(r):
        return [(c["start"] + A.STAT, c["last"], k) for c in cl[r] if c["dur"] >= A.STAT for k in [F1.decide(*F1.foot_metrics(r, c["box"], 0, 0.25))] if k]

    variants = [("box (E8)", {r: e8(r) for r in recs})]
    methods = [m for m in ("farneback", "farneback_short", "raft") if (OUT / m).exists() and all((OUT / m / f"{r}.json").exists() for r in recs)]
    stats_line = []
    for m in methods:
        fl = {r: json.loads((OUT / m / f"{r}.json").read_text())["frames"] for r in recs}
        # how still are E8 stops, how fast are boxes overall (sanity)
        lut = {r: {(round(f["t"], 1), round(b[0]), round(b[1])): fb[1] for fy_, f in zip(fy[r], fl[r]) for b, fb in zip(fy_["boxes"], f["b"])}
               for r in recs}
        v_stop = [(lut[r].get((round(t, 1), round(b[0]), round(b[1]))), b[3] - b[1]) for r in recs for c in cl[r]
                  if c["dur"] >= A.STAT for t, b in zip(c["times"], c["boxes"])]
        v_stop = np.array([x / max(1.0, h) for x, h in v_stop if x is not None], float)
        stats_line.append(f"{m}: inside E8 stops, the box flow (75th percentile) is below 0.05 / 0.1 / 0.2 box-heights per "
                          "second on " + " / ".join(f"{np.mean(v_stop < tau):.0%}" for tau in TAUS) + " of the frames")
        for tau in TAUS:
            fs = {r: [(a + A.STAT, b, k) for a, b, box in flow_tracks(r, fy[r], fl[r], tau)
                      for k in [F1.decide(*F1.foot_metrics(r, box, 0, 0.25))] if k] for r in recs}
            variants.append((f"{m}, tau {tau}: flow", fs))
            variants.append((f"{m}, tau {tau}: E8 or flow", {r: variants[0][1][r] + fs[r] for r in recs}))
            keep = {}
            for r in recs:
                out = []
                for c in cl[r]:
                    if c["dur"] < A.STAT:
                        continue
                    k = F1.decide(*F1.foot_metrics(r, c["box"], 0, 0.25))
                    if not k:
                        continue
                    vs = [lut[r].get((round(t, 1), round(b[0]), round(b[1]))) for t, b in zip(c["times"], c["boxes"])]
                    vs = [x / max(1.0, b[3] - b[1]) for x, b in zip(vs, c["boxes"]) if x is not None]
                    if vs and np.mean(np.array(vs) < tau) >= 0.5:
                        out.append((c["start"] + A.STAT, c["last"], k))
                keep[r] = out
            variants.append((f"{m}, tau {tau}: E8 and flow", keep))
    res = {}
    for name, ev in variants:
        for pol in ("on", "merged"):
            al = {r: A.merge([(a, b) for a, b, k in ev[r] if pol == "merged" or k == "on"]) for r in recs}
            res[(name, pol, "all")] = F1.score(al, segs, recs, pol, F1.HOURS)
            for s, rr in site_recs.items():
                res[(name, pol, s)] = F1.score(al, segs, rr, pol, hrs[s])
    L = ["# E38: optical-flow stillness instead of / next to E8's box-overlap check", "",
         f"Flow methods scored: {', '.join(methods) or 'none yet'}. Same YOLO11n detections (5 fps), same footprint rule and "
         "scoring as E8 (v4 labels, 3.8 h).", ""] + [f"- {x}" for x in stats_line] + [""]
    for pol, title in (("merged", "Merged policy (on the tracks or too close)"), ("on", "On-track policy (alarm only on the tracks)")):
        L += [f"## {title}", "", "| Stop finder | Recall | False/h | Precision | F1 | 10th: recall / false/h | bicentennial: recall / false/h |",
              "|---|---|---|---|---|---|---|"]
        for name, _ in variants:
            a = res[(name, pol, "all")]; t_ = res[(name, pol, "10th")]; b = res[(name, pol, "bicentennial")]
            L.append(f"| {name} | {a['recall']:.2f} ({a['caught']}/{a['n']}) | {a['false_h']:.1f} | {a['precision']:.2f} | {a['F1']:.2f} | "
                     f"{t_['recall']:.2f} / {t_['false_h']:.1f} | {b['recall']:.2f} / {b['false_h']:.1f} |")
        L.append("")
    p = HERE / f"flow_results{os.environ.get('RCS_OUT_TAG', '')}.md"
    old = p.read_text() if p.exists() else ""
    notes = "\n## What it shows" + old.split("\n## What it shows", 1)[1] if "\n## What it shows" in old else ""
    p.write_text("\n".join(L) + "\n" + notes)
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    if "--pairs" in ARGS:
        make_pairs(ARGS[ARGS.index("--pairs") + 1]); raise SystemExit(0)
    if "--video" in ARGS:
        make_video(ARGS[ARGS.index("--video") + 1]); raise SystemExit(0)
    if "--flow" in ARGS:
        i = ARGS.index("--flow"); run_flow(ARGS[i + 1], ARGS[i + 2]); raise SystemExit(0)
    raise SystemExit(score())
