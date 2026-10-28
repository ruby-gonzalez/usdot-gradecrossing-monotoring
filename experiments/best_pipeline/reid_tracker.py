"""E44: does a tracker that knows which vehicle is which remove the 'stops' stitched from different vehicles (E42)?

The E8 stop grouping is ID-free: a box continues a stop if it overlaps the stop's first box by IoU >= 0.5, so a dense
stream of cars, or a long truck crossing slowly, can form a 3-s 'stop' (4 of the 14 false alarms in E42, all at the
10th). Here YOLO11m (same weights, 960 px, 5 fps) runs with BoT-SORT + re-identification (appearance features from the
detector itself, ultralytics `with_reid: True, model: auto`), and the Track 1 rule (v2: E41 + dwell + 5 % beyond the
tracks) is applied to the tracked boxes in three ways:
  ID-free        the pipeline v2 rule on the tracked boxes, IDs ignored (the reference: same boxes)
  ID share >= s  ID-free stops, kept only if one track ID holds >= s of the stop's boxes (a stream of cars has many IDs)
  per ID         stops formed inside one track ID only (box keeps IoU >= 0.5 with the ID's box at the stop start)
Scored as E42 (v4 labels; merged / on-track; false alarms per hour), plus the 4 stitched false alarms of E42.

    .venv-vjepa/bin/python experiments/best_pipeline/reid_tracker.py --track [REC ...]   # ~4 min per recording on MPS
    .venv-vjepa/bin/python experiments/best_pipeline/reid_tracker.py --score
Writes data/best_pipeline/tracks/<rec>.json and experiments/best_pipeline/reid_tracker_results.md
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("RCS_DATASET", "railway_crossing_stops_v4")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARGS = list(sys.argv[1:]); sys.argv = [sys.argv[0]]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
from pipelines.common.geometry import DrawnZones, StationaryClusters, iou, merge_intervals  # noqa: E402
from pipelines.common.yolo import KEEP  # noqa: E402
from pipelines.best.run import track1_events  # noqa: E402
import fixes as FX  # noqa: E402
import render as RD  # noqa: E402

A, F1 = FX.A, FX.F1
TR = ROOT / "data" / "best_pipeline" / "tracks"


def tracker_cfg() -> str:
    import ultralytics
    import yaml
    cfg = yaml.safe_load(open(Path(ultralytics.__file__).parent / "cfg" / "trackers" / "botsort.yaml"))
    cfg.update(with_reid=True, model="auto")
    p = TR / "botsort_reid.yaml"; TR.mkdir(parents=True, exist_ok=True); yaml.safe_dump(cfg, open(p, "w"))
    return str(p)


def track(rec: str, device: str = "mps", rate: float = 5.0) -> None:
    from ultralytics import YOLO
    dst = TR / f"{rec}.json"
    if dst.exists():
        return
    model = YOLO(str(ROOT / "weights" / "yolo11m.pt")); cfg = tracker_cfg()
    cap = cv2.VideoCapture(str(RD.video_path(rec))); fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    size = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
    every = max(1, int(round(fps / rate))); frames = []; k = 0; tic = time.time()
    while cap.grab():
        if k % every == 0:
            ok, img = cap.retrieve()
            if ok:
                r = model.track(img, persist=True, tracker=cfg, imgsz=960, conf=0.25, classes=list(KEEP), device=device, verbose=False)[0]
                ids = r.boxes.id.tolist() if r.boxes.id is not None else [-1] * len(r.boxes)
                frames.append({"t": round(k / fps, 3), "boxes": [[round(v, 1) for v in b] + [KEEP[int(c)], round(float(p), 3), int(i)]
                               for b, c, p, i in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist(), ids)]})
        k += 1
    dst.write_text(json.dumps({"fps": fps, "size": size, "frames": frames, "tracker": "botsort+reid(auto)", "seconds": round(time.time() - tic)}))
    print(rec, len(frames), "frames", round(time.time() - tic), "s", flush=True)


def id_free(det, zf, share=None):
    """pipeline v2 Track 1 on the tracked boxes; with `share`, drop stops where no single ID holds >= share of the boxes"""
    ev = track1_events(det, zf)
    if share is None:
        return ev
    zones = DrawnZones.load(zf, tuple(det["size"]))
    sc = StationaryClusters(); idx = {}
    for f in det["frames"]:
        sc.update(f["t"], f["boxes"])
        for b in f["boxes"]:
            idx[(f["t"], tuple(np.float32(b[:4])))] = b[6]
    keep = []
    cl = sc.finish()
    for e in ev:
        if e.get("rule") == "dwell":
            keep.append(e); continue
        c = min(cl, key=lambda c: abs(c.start - e["start"]) + abs(c.last - e["end"]))
        ids = [idx.get((t, tuple(b)), -1) for t, b in zip(c.times, c.boxes)]
        top = Counter(i for i in ids if i >= 0).most_common(1)
        if top and top[0][1] / len(ids) >= share:
            keep.append(e)
    return keep


def per_id(det, zf, stat=3.0):
    """stops inside one track ID: the ID's box keeps IoU >= 0.5 with its box at the stop start for >= stat s"""
    zones = DrawnZones.load(zf, tuple(det["size"]), far_share=0.05)
    by = {}
    for f in det["frames"]:
        for b in f["boxes"]:
            if b[4] != "person" and b[6] >= 0:
                by.setdefault(b[6], []).append((f["t"], np.array(b[:4], np.float32)))
    out = []
    for seq in by.values():
        i = 0
        while i < len(seq):
            t0, a = seq[i]; j = i; boxes = [a]
            while j + 1 < len(seq) and seq[j + 1][0] - seq[j][0] <= 1.0 and iou(a, seq[j + 1][1]) >= 0.5:
                j += 1; boxes.append(seq[j][1])
            if seq[j][0] - t0 >= stat:
                box = np.median(np.stack(boxes), 0); kind, on, cl = zones.kind(box)
                if kind:
                    out.append({"start": t0, "end": seq[j][0], "alarm_at": t0 + stat, "kind": kind, "box": box.tolist()})
            i = j + 1
    from pipelines.common.geometry import dwell_events
    dw = dwell_events(det["frames"], zones)
    spans = merge_intervals([(e["alarm_at"] - 1.0, e["end"] + 1.0) for e in out if e["kind"] == "on"], gap=0.0)
    return out + [d for d in dw if not any(a <= d["alarm_at"] and d["end"] <= b for a, b in spans)]


def score() -> int:
    recs = sorted(p.stem for p in TR.glob("*.json") if not p.stem.startswith("botsort"))
    segl = []
    for s in csv.DictReader(open(A.DS / "annotations" / "segments.csv")):
        sub = s["sublabel"]; cls = "on" if sub in A.ON else "close" if sub in A.CLOSE_SUB else "safe" if sub in A.SAFE else None
        segl.append({"recording": s["recording"], "cls": cls, "start": float(s["event_start_s"]), "end": float(s["event_end_s"])})
    hours = sum(float(x["duration_s"]) for x in csv.DictReader(open(A.DS / "annotations" / "recordings.csv")) if x["recording"] in recs) / 3600
    dets = {r: json.loads((TR / f"{r}.json").read_text()) for r in recs}
    zf = {r: ROOT / "data" / "zones_v2" / f"{r}.json" for r in recs}
    base = {r: json.loads((RD.RUNS / r / "track1.json").read_text()) for r in recs}       # pipeline v2 on its own detections
    cases = [c for c in json.loads((RD.B / "errors" / "cases.json").read_text()) if c["type"] == "FALSE ALARM" and c["recording"] in recs]
    stitched = [c for c in cases if c["recording"].startswith("10th") and c["recording"] in
                {"10th_DSCF0315", "10th_DSCF0320", "10th_DSCF0373", "10th_DSCF0390"}]
    V = [("pipeline v2, its own detections (no tracker)", base),
         ("tracked boxes, ID-free (reference)", {r: id_free(dets[r], zf[r]) for r in recs})]
    for s in (0.5, 0.6, 0.7, 0.8):
        V.append((f"tracked boxes, one ID holds >= {s:.0%} of the stop", {r: id_free(dets[r], zf[r], s) for r in recs}))
    V.append(("stops inside one track ID", {r: per_id(dets[r], zf[r]) for r in recs}))
    L = [f"# E44: a re-identifying tracker (BoT-SORT + ReID) for the stop rule, {len(recs)} recordings, {hours:.2f} h", "",
         "| Variant | Merged recall | False/h | Precision | On-track recall | On-track false/h | E42 false alarms left (all 14 / 4 stitched) |",
         "|---|---|---|---|---|---|---|"]
    for name, e in V:
        al = {r: A.merge([(x["alarm_at"], x["end"]) for x in e[r]]) for r in recs}
        alo = {r: A.merge([(x["alarm_at"], x["end"]) for x in e[r] if x["kind"] == "on"]) for r in recs}
        m = F1.score(al, segl, recs, "merged", hours); o = F1.score(alo, segl, recs, "on", hours)
        left = lambda cs: sum(any(A.overlaps(a, b, c["t"], c["end"]) for a, b in al[c["recording"]]) for c in cs)
        L.append(f"| {name} | {m['recall']:.2f} ({m['caught']}/{m['n']}) | {m['false_h']:.1f} | {m['precision']:.2f} | "
                 f"{o['recall']:.2f} ({o['caught']}/{o['n']}) | {o['false_h']:.1f} | {left(cases)}/{len(cases)} · {left(stitched)}/{len(stitched)} |")
        print(L[-1], flush=True)
    secs = [dets[r].get("seconds", 0) for r in recs]
    L += ["", f"Tracking time on the Mac (MPS): median {np.median(secs):.0f} s per 10-minute recording."]
    p = HERE / "reid_tracker_results.md"; old = p.read_text() if p.exists() else ""
    notes = "\n## What it shows" + old.split("\n## What it shows", 1)[1] if "\n## What it shows" in old else ""
    p.write_text("\n".join(L) + "\n" + notes)
    return 0


def main() -> int:
    if "--track" in ARGS:
        recs = [a for a in ARGS if not a.startswith("--")] or sorted(p.name for p in RD.RUNS.iterdir() if (p / "detections.json").exists())
        # the 10th (where the stitched stops are) first
        for r in sorted(recs, key=lambda r: (not r.startswith("10th"), r)):
            track(r)
        return 0
    return score()


if __name__ == "__main__":
    raise SystemExit(main())
