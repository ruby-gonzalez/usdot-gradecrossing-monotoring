"""E42c: mitigations for the flaws found in E42, tested on the best pipeline's YOLO11m detections (v4 labels).

  G appearance   a new box continues a stop only if it looks like the same vehicle: HSV colour histogram of the inner
                 70% of the box vs the stop's first box (Bhattacharyya distance <= g). A stream of different cars can
                 no longer form one 'stop'. Histograms of every box near the crossing area are cached (--cache).
  C dwell        a vehicle on the rails (>= 5% of its footprint) for >= 5 s, moving or not, raises ON (fixes.py)
  D far 5%       CLOSE at >= 5% of the footprint for the too-close areas beyond the tracks (seen from the camera), 10%
                 for the near ones
  H cut-off      a box cut off by the image edge is judged by its distance to the rail zone (E8: within 0.75 box-heights)
                 instead of its share in a drawn too-close area (the drawn area reaches into the corner of the picture)
Scored as fixes.py; 'late +3 s' also counts an alarm up to 3 s after the clip's end.

    .venv-vjepa/bin/python experiments/best_pipeline/mitigations.py --cache      # once (reads the videos)
    .venv-vjepa/bin/python experiments/best_pipeline/mitigations.py
Writes data/best_pipeline/hist/<rec>.npz and experiments/best_pipeline/mitigations_results.md
"""

from __future__ import annotations

import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("RCS_DATASET", "railway_crossing_stops_v4")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARGS = list(sys.argv[1:]); sys.argv = [sys.argv[0]]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
from pipelines.common.geometry import DrawnZones, iou  # noqa: E402
import fixes as FX  # noqa: E402
import render as RD  # noqa: E402

A, F1 = FX.A, FX.F1
RUNS = FX.RUNS; HC = ROOT / "data" / "best_pipeline" / "hist"


def near_area(zones, box, dil):
    sy, sx = zones.footprint(box)
    return bool(dil[sy, sx].any())


def cache(rec):
    det = json.loads((RUNS / rec / "detections.json").read_text())
    zones = DrawnZones.load(ROOT / "data" / "zones_v2" / f"{rec}.json", tuple(det["size"]))
    dil = cv2.dilate((zones.area > 0).astype(np.uint8), np.ones((121, 121), np.uint8)) > 0
    cap = cv2.VideoCapture(str(RD.video_path(rec))); fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    want = {int(round(f["t"] * fps)): k for k, f in enumerate(det["frames"])}
    keys, hs = [], []
    i = 0
    while cap.grab():
        if i in want:
            k = want[i]; boxes = det["frames"][k]["boxes"]
            sel = [j for j, b in enumerate(boxes) if b[4] != "person" and near_area(zones, b, dil)]
            if sel:
                ok, img = cap.retrieve()
                if ok:
                    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
                    for j in sel:
                        x1, y1, x2, y2 = boxes[j][:4]; w, h = x2 - x1, y2 - y1
                        c = hsv[int(max(0, y1 + .15 * h)):int(max(y1 + .15 * h + 1, y2 - .15 * h)), int(max(0, x1 + .15 * w)):int(max(x1 + .15 * w + 1, x2 - .15 * w))]
                        hh = cv2.calcHist([c], [0, 1], None, [18, 8], [0, 180, 0, 256]); hs.append(cv2.normalize(hh, hh).flatten())
                        keys.append((k, j))
        i += 1
    HC.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(HC / f"{rec}.npz", keys=np.array(keys, np.int32).reshape(-1, 2), h=np.array(hs, np.float32).reshape(-1, 144))
    return rec, len(keys)


def far_mask(zones):
    """too-close polygons beyond the tracks (their centre lies farther up the picture than the rail zone's centre)"""
    z = zones._raw
    ry = np.mean(np.asarray(z["rail"], float)[:, 1]); m = np.zeros_like(zones.close)
    for q in z["approach"]:
        if np.mean(np.asarray(q, float)[:, 1]) < ry:
            cv2.fillPoly(m, [np.round(np.asarray(q, np.float32)).astype(np.int32)], 255)
    return m


def stops(rec, det, zones, H, g=None, far5=False, cut_dist=False, stat=3.0):
    """E8 stop grouping (IoU >= 0.5 with the first box), optionally with the appearance gate g"""
    active, done = [], []
    for k, f in enumerate(det["frames"]):
        t = f["t"]
        done += [c for c in active if t - c["last"] > 1.0]; active = [c for c in active if t - c["last"] <= 1.0]
        for j, b in enumerate(f["boxes"]):
            if b[4] == "person":
                continue
            bb = np.array(b[:4], np.float32); hb = H.get((k, j)); best, bi = None, 0.5
            for c in active:
                v = iou(c["anchor"], bb)
                if v >= bi:
                    if g is not None and hb is not None and c["h"] is not None and \
                            cv2.compareHist(c["h"], hb, cv2.HISTCMP_BHATTACHARYYA) > g:
                        continue                                    # looks like a different vehicle
                    best, bi = c, v
            if best is None:
                active.append({"anchor": bb, "h": hb, "start": t, "last": t, "boxes": [bb]})
            else:
                best["last"] = t; best["boxes"].append(bb)
    out = []
    for c in done + active:
        if c["last"] - c["start"] < stat:
            continue
        box = np.median(np.stack(c["boxes"]), axis=0); sy, sx = zones.footprint(box)
        on = float((zones.rail[sy, sx] > 0).mean())
        if on >= 0.05:
            out.append((c["start"] + stat, c["last"], "on")); continue
        if cut_dist and FX.cut(box, det["size"]):
            d = float(zones._dt[sy, sx].min()) / max(1.0, box[3] - box[1])
            if d <= 0.75:
                out.append((c["start"] + stat, c["last"], "close"))
            continue
        cl = float((zones.close[sy, sx] > 0).mean())
        thr = 0.05 if (far5 and (zones._far[sy, sx] > 0).any()) else 0.10
        if cl >= thr:
            out.append((c["start"] + stat, c["last"], "close"))
    return out


def main() -> int:
    recs = sorted(p.name for p in RUNS.iterdir() if (p / "detections.json").exists())
    if "--cache" in ARGS:
        with ProcessPoolExecutor(4) as ex:
            for r, n in ex.map(cache, recs):
                print(r, n, "box histograms", flush=True)
        return 0
    segl = []
    for s in csv.DictReader(open(A.DS / "annotations" / "segments.csv")):
        sub = s["sublabel"]; cls = "on" if sub in A.ON else "close" if sub in A.CLOSE_SUB else "safe" if sub in A.SAFE else None
        segl.append({"recording": s["recording"], "cls": cls, "start": float(s["event_start_s"]), "end": float(s["event_end_s"])})
    late = [dict(s, end=s["end"] + (2.0 if s["cls"] in ("on", "close") else 0.0)) for s in segl]
    hours = sum(float(x["duration_s"]) for x in csv.DictReader(open(A.DS / "annotations" / "recordings.csv"))) / 3600
    dets = {r: json.loads((RUNS / r / "detections.json").read_text()) for r in recs}
    zs = {}
    for r in recs:
        z = DrawnZones.load(ROOT / "data" / "zones_v2" / f"{r}.json", tuple(dets[r]["size"]))
        z._raw = json.loads((ROOT / "data" / "zones_v2" / f"{r}.json").read_text()); z._far = far_mask(z)
        z._dt = cv2.distanceTransform(255 - z.rail, cv2.DIST_L2, 5); zs[r] = z
    Hs = {}
    for r in recs:
        d = np.load(HC / f"{r}.npz"); Hs[r] = {(int(k), int(j)): h for (k, j), h in zip(d["keys"], d["h"])}
    dw = {r: FX.dwell(r, dets[r], zs[r]) for r in recs}
    V = [("baseline (E41)", {}, False)]
    V += [(f"G appearance <= {g}", {"g": g}, False) for g in (0.3, 0.4, 0.5, 0.6)]
    V += [("C dwell on rails", {}, True), ("D far 5%", {"far5": True}, False), ("H cut-off by distance", {"cut_dist": True}, False)]
    V += [("G0.5 + C + D", {"g": 0.5, "far5": True}, True), ("G0.5 + C + D + H", {"g": 0.5, "far5": True, "cut_dist": True}, True),
          ("C + D", {"far5": True}, True), ("C + D + H", {"far5": True, "cut_dist": True}, True)]
    L = ["# E42c: mitigations on the best pipeline's detections (YOLO11m, hand-drawn zones, v4 labels)", "",
         "| Variant | Merged recall | False/h | Precision | On-track recall | On-track false/h | Merged, late +3 s | False/h |",
         "|---|---|---|---|---|---|---|---|"]
    for name, kw, use_dw in V:
        e = {r: stops(r, dets[r], zs[r], Hs[r], **kw) + (dw[r] if use_dw else []) for r in recs}
        al = {r: A.merge([(a, b) for a, b, k in e[r]]) for r in recs}; alo = {r: A.merge([(a, b) for a, b, k in e[r] if k == "on"]) for r in recs}
        m = F1.score(al, segl, recs, "merged", hours); o = F1.score(alo, segl, recs, "on", hours); ml = F1.score(al, late, recs, "merged", hours)
        L.append(f"| {name} | {m['recall']:.2f} ({m['caught']}/{m['n']}) | {m['false_h']:.1f} | {m['precision']:.2f} | "
                 f"{o['recall']:.2f} ({o['caught']}/{o['n']}) | {o['false_h']:.1f} | {ml['recall']:.2f} ({ml['caught']}/{ml['n']}) | {ml['false_h']:.1f} |")
        print(L[-1], flush=True)
    p = HERE / "mitigations_results.md"
    old = p.read_text() if p.exists() else ""
    notes = "\n## What it shows" + old.split("\n## What it shows", 1)[1] if "\n## What it shows" in old else ""
    p.write_text("\n".join(L) + "\n" + notes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
