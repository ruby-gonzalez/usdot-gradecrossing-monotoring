"""E45: frame stabilisation against camera shake for the Track 1 stop rule.

E42: in the storm recording 10th_DSCF0348 the camera shakes, boxes jump between frames and no stable 'stop' forms (2 of
its missed clips). Here every analysed frame (5 fps) is registered to the empty reference of the camera (empty.jpg of
the pipeline run) with the occupancy monitor's FrameAligner (LK points outside the crossing area, forward/backward check,
RANSAC similarity transform; a failed estimate keeps the last good one for 2 s). YOLO boxes are moved into reference
coordinates (corners through the inverse transform, then their bounding box), and the pipeline v2 Track 1 rule runs on
them. The zones were drawn on the reference view, so they need no change.
Recordings: the two with storm / shake tags and two calm ones as a check that it does no harm.

    .venv-vjepa/bin/python experiments/best_pipeline/stabilise.py
Writes data/best_pipeline/stabilise/<rec>.json (per-frame transform) and experiments/best_pipeline/stabilise_results.md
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
sys.argv = [sys.argv[0]]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / "occupancy_monitor"))
from crossing_monitor.alignment import FrameAligner  # noqa: E402
from crossing_monitor.config import AlignmentConfig  # noqa: E402
from pipelines.common.geometry import DrawnZones  # noqa: E402
from pipelines.best.run import track1_events  # noqa: E402
import fixes as FX  # noqa: E402
import render as RD  # noqa: E402

A, F1 = FX.A, FX.F1
OUT = RD.B / "stabilise"
RECS = ["10th_DSCF0348", "10th_DSCF0344", "10th_DSCF0315", "bicentennial_DSCF0384"]


def transforms(rec):
    dst = OUT / f"{rec}.json"
    if dst.exists():
        return rec
    det = json.loads((RD.RUNS / rec / "detections.json").read_text())
    zones = DrawnZones.load(ROOT / "data" / "zones_v2" / f"{rec}.json", tuple(det["size"]))
    anchor = cv2.cvtColor(cv2.imread(str(RD.RUNS / rec / "empty.jpg")), cv2.COLOR_BGR2GRAY)
    mask = cv2.dilate((zones.area > 0).astype(np.uint8) * 255, np.ones((41, 41), np.uint8))
    al = FrameAligner(anchor, AlignmentConfig(), mask)
    cap = cv2.VideoCapture(str(RD.video_path(rec))); fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    want = {int(round(f["t"] * fps)): f["t"] for f in det["frames"]}; out = {}; i = 0
    while cap.grab():
        if i in want:
            ok, img = cap.retrieve()
            if ok:
                g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                if g.shape != anchor.shape:
                    g = cv2.resize(g, anchor.shape[::-1])
                r = al.estimate(g, want[i])
                out[str(want[i])] = {"status": r.status, "m": None if r.matrix is None else np.round(r.matrix, 5).tolist(),
                                     "dx": round(r.dx, 2), "dy": round(r.dy, 2)}
        i += 1
    OUT.mkdir(parents=True, exist_ok=True); dst.write_text(json.dumps(out))
    return rec


def stabilised(det, tf):
    frames = []
    for f in det["frames"]:
        x = tf.get(str(f["t"])); boxes = f["boxes"]
        if x and x["m"] is not None:
            m = np.vstack([np.array(x["m"], np.float64), [0, 0, 1]]); inv = np.linalg.inv(m)[:2]
            nb = []
            for b in boxes:
                c = np.array([[b[0], b[1]], [b[2], b[1]], [b[0], b[3]], [b[2], b[3]]], np.float64) @ inv[:, :2].T + inv[:, 2]
                nb.append([*np.round([c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max()], 1).tolist(), *b[4:]])
            boxes = nb
        frames.append({"t": f["t"], "boxes": boxes})
    return dict(det, frames=frames)


def main() -> int:
    with ProcessPoolExecutor(2) as ex:
        for r in ex.map(transforms, RECS):
            print(r, "transforms", flush=True)
    segl = []
    for s in csv.DictReader(open(A.DS / "annotations" / "segments.csv")):
        sub = s["sublabel"]; cls = "on" if sub in A.ON else "close" if sub in A.CLOSE_SUB else "safe" if sub in A.SAFE else None
        segl.append({"recording": s["recording"], "cls": cls, "start": float(s["event_start_s"]), "end": float(s["event_end_s"])})
    dur = {x["recording"]: float(x["duration_s"]) for x in csv.DictReader(open(A.DS / "annotations" / "recordings.csv"))}
    L = ["# E45: frame stabilisation (registration to the empty reference) before the Track 1 stop rule", "",
         "| Recording | Shake: median / 95th pct shift (px) | Frames registered / held / failed | Recall without -> with | False alarms without -> with | On-track recall without -> with |",
         "|---|---|---|---|---|---|"]
    for rec in RECS:
        det = json.loads((RD.RUNS / rec / "detections.json").read_text()); tf = json.loads((OUT / f"{rec}.json").read_text())
        zf = ROOT / "data" / "zones_v2" / f"{rec}.json"
        sh = np.array([np.hypot(x["dx"], x["dy"]) for x in tf.values()]); st = [x["status"] for x in tf.values()]
        res = []
        for d in (det, stabilised(det, tf)):
            ev = track1_events(d, zf); h = dur[rec] / 3600
            m = F1.score({rec: A.merge([(e["alarm_at"], e["end"]) for e in ev])}, segl, [rec], "merged", h)
            o = F1.score({rec: A.merge([(e["alarm_at"], e["end"]) for e in ev if e["kind"] == "on"])}, segl, [rec], "on", h)
            res.append((m, o))
        (m0, o0), (m1, o1) = res
        L.append(f"| {rec} | {np.median(sh):.1f} / {np.percentile(sh, 95):.1f} | "
                 f"{sum(s in ('aligned', 'identity') for s in st)} / {st.count('held')} / {st.count('failed')} | "
                 f"{m0['caught']}/{m0['n']} -> {m1['caught']}/{m1['n']} | {m0['false_h'] * dur[rec] / 3600:.0f} -> {m1['false_h'] * dur[rec] / 3600:.0f} | "
                 f"{o0['caught']}/{o0['n']} -> {o1['caught']}/{o1['n']} |")
        print(L[-1], flush=True)
    p = HERE / "stabilise_results.md"; old = p.read_text() if p.exists() else ""
    notes = "\n## What it shows" + old.split("\n## What it shows", 1)[1] if "\n## What it shows" in old else ""
    p.write_text("\n".join(L) + "\n" + notes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
