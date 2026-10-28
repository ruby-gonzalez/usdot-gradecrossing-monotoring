"""E42b: candidate fixes for the error types found in E42, tested on the best pipeline's own YOLO11m detections.

Baseline = E41 Track 1 (pipelines/best: stop = boxes keep IoU >= 0.5 with the first box for >= 3 s; footprint = bottom
quarter of the median box; ON >= 5% in the rail zone, CLOSE >= 10% in a too-close area). Variants change one thing:
  A still        the stop must really stand still: box centre travels <= 0.5 box-heights and consecutive boxes keep
                 IoU >= 0.5 (removes 'stops' stitched from a stream of passing vehicles or a long truck crossing)
  B 4 s          alarm only once the stop has lasted 4 s instead of 3 s
  C dwell        extra ON alarm: a vehicle followed frame to frame (IoU >= 0.3 with its last box, gaps <= 1 s) whose
                 footprint stays >= 5% in the rail zone for >= 5 s, moving or not (slow / creeping vehicles on the rails)
  D close 5%     CLOSE when >= 5% of the footprint is in a too-close area
  E 2.5 s        stop time 2.5 s
  F cut-off      no CLOSE alarm for a box cut off by the bottom or side edge of the picture (its ground contact is unknown)
Scoring as everywhere (v4 labels): an alarm catches a clip if they overlap within 1 s. 'late +3 s' also counts an
alarm that starts up to 3 s after the clip ends (a 3-s rule cannot fire earlier than 3 s after the stop begins; many
clips are 4-5 s long and end before that).

    .venv-vjepa/bin/python experiments/best_pipeline/fixes.py
Writes experiments/best_pipeline/fixes_results.md
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("RCS_DATASET", "railway_crossing_stops_v4")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.argv = [sys.argv[0]]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments" / "railwayvids" / "geometry"))
from pipelines.common.geometry import DrawnZones, StationaryClusters, iou  # noqa: E402
import error_audit as A  # noqa: E402
import fix1_footprint as F1  # noqa: E402

RUNS = ROOT / "data" / "best_pipeline" / "runs"


def cut(box, size):
    return box[3] >= size[1] - 8 or box[0] <= 3 or box[2] >= size[0] - 3


def stops(rec, det, zones, stat=3.0, still=False, close_thr=0.10, no_cut_close=False):
    sc = StationaryClusters()
    for f in det["frames"]:
        sc.update(f["t"], f["boxes"])
    out = []
    for c in sc.finish():
        dur = c.last - c.start
        if dur < stat:
            continue
        bx = np.stack(c.boxes); box = np.median(bx, axis=0); h = max(1.0, float(np.median(bx[:, 3] - bx[:, 1])))
        if still:
            cen = np.c_[(bx[:, 0] + bx[:, 2]) / 2, bx[:, 3]]
            cons = [iou(a, b) for a, b in zip(bx[:-1], bx[1:])]
            if np.linalg.norm(cen.max(0) - cen.min(0)) / h > 0.5 or (cons and min(cons) < 0.5):
                continue
        sy, sx = zones.footprint(box)
        on = float((zones.rail[sy, sx] > 0).mean()); cl = float((zones.close[sy, sx] > 0).mean())
        kind = "on" if on >= 0.05 else ("close" if cl >= close_thr else None)
        if kind == "close" and no_cut_close and cut(box, det["size"]):
            kind = None
        if kind:
            out.append((c.start + stat, c.last, kind))
    return out


def dwell(rec, det, zones, min_s=5.0):
    """vehicles followed frame to frame whose footprint stays on the rails >= min_s (moving or not)"""
    active, done = [], []
    for f in det["frames"]:
        t = f["t"]
        done += [tr for tr in active if t - tr["t"][-1] > 1.0]; active = [tr for tr in active if t - tr["t"][-1] <= 1.0]
        used = set()
        for b in f["boxes"]:
            if b[4] == "person":
                continue
            bb = np.array(b[:4], float); best, bi = None, 0.3
            for tr in active:
                if id(tr) not in used:
                    v = iou(tr["box"][-1], bb)
                    if v >= bi:
                        best, bi = tr, v
            if best is None:
                best = {"t": [], "box": [], "on": []}; active.append(best)
            used.add(id(best)); sy, sx = zones.footprint(bb)
            best["t"].append(t); best["box"].append(bb); best["on"].append(float((zones.rail[sy, sx] > 0).mean()) >= 0.05)
    out = []
    for tr in done + active:
        t, on = np.array(tr["t"]), np.array(tr["on"]); i = 0
        while i < len(t):
            if not on[i]:
                i += 1; continue
            j = i
            while j + 1 < len(t) and on[j + 1] and t[j + 1] - t[j] <= 1.0:
                j += 1
            if t[j] - t[i] >= min_s:
                out.append((t[i] + min_s, t[j], "on"))
            i = j + 1
    return out


def main() -> int:
    segl = []
    for s in csv.DictReader(open(A.DS / "annotations" / "segments.csv")):
        sub = s["sublabel"]
        cls = "on" if sub in A.ON else "close" if sub in A.CLOSE_SUB else "safe" if sub in A.SAFE else None
        segl.append({"recording": s["recording"], "cls": cls, "start": float(s["event_start_s"]), "end": float(s["event_end_s"])})
    late = [dict(s, end=s["end"] + (2.0 if s["cls"] in ("on", "close") else 0.0)) for s in segl]   # +1 s TOL = +3 s
    recs = sorted(p.name for p in RUNS.iterdir() if (p / "detections.json").exists())
    hours = sum(float(x["duration_s"]) for x in csv.DictReader(open(A.DS / "annotations" / "recordings.csv"))) / 3600
    dets = {r: json.loads((RUNS / r / "detections.json").read_text()) for r in recs}
    zs = {r: DrawnZones.load(ROOT / "data" / "zones_v2" / f"{r}.json", tuple(dets[r]["size"])) for r in recs}
    V = {"baseline (E41)": dict(), "A still": dict(still=True), "B 4 s": dict(stat=4.0), "D close 5%": dict(close_thr=0.05),
         "E 2.5 s": dict(stat=2.5), "F no CLOSE for cut-off boxes": dict(no_cut_close=True)}
    ev = {k: {r: stops(r, dets[r], zs[r], **kw) for r in recs} for k, kw in V.items()}
    dw = {r: dwell(r, dets[r], zs[r]) for r in recs}
    ev["C dwell on rails >= 5 s (added)"] = {r: ev["baseline (E41)"][r] + dw[r] for r in recs}
    ev["A + C + D"] = {r: stops(r, dets[r], zs[r], still=True, close_thr=0.05) + dw[r] for r in recs}
    ev["A + C + D + E"] = {r: stops(r, dets[r], zs[r], stat=2.5, still=True, close_thr=0.05) + dw[r] for r in recs}
    L = ["# E42b: candidate fixes on the best pipeline's detections (YOLO11m, hand-drawn zones, v4 labels)", "",
         "| Variant | Merged recall | False/h | Precision | On-track recall | On-track false/h | Merged recall, late +3 s | False/h |",
         "|---|---|---|---|---|---|---|---|"]
    for name, e in ev.items():
        al = {r: A.merge([(a, b) for a, b, k in e[r]]) for r in recs}
        alo = {r: A.merge([(a, b) for a, b, k in e[r] if k == "on"]) for r in recs}
        m = F1.score(al, segl, recs, "merged", hours); o = F1.score(alo, segl, recs, "on", hours); ml = F1.score(al, late, recs, "merged", hours)
        L.append(f"| {name} | {m['recall']:.2f} ({m['caught']}/{m['n']}) | {m['false_h']:.1f} | {m['precision']:.2f} | "
                 f"{o['recall']:.2f} ({o['caught']}/{o['n']}) | {o['false_h']:.1f} | {ml['recall']:.2f} ({ml['caught']}/{ml['n']}) | {ml['false_h']:.1f} |")
        print(L[-1], flush=True)
    p = HERE / "fixes_results.md"
    old = p.read_text() if p.exists() else ""
    notes = "\n## What it shows" + old.split("\n## What it shows", 1)[1] if "\n## What it shows" in old else ""
    p.write_text("\n".join(L) + "\n" + notes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
