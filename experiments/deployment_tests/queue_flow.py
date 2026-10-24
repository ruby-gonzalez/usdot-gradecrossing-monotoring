"""E40: optical flow as a filter for the CHECK queue (the operator's review list), not for alarms.

CHECK items = kNN on V-JEPA (k=50, danger >= 0.6 held 3 s) with no YOLO + geometry alarm within 1 s (check_queue_models.py),
YOLO + geometry on the hand-drawn zones (E39 baseline: rail zone + >= 10% of the footprint in a too-close area).
For every item, the RAFT flow of the YOLO boxes whose footprint touches the crossing area (rail zone + too-close
areas), from flow_stillness.py (camera motion removed, 75th-percentile speed, box-heights per second):
  still frame   some area box moves slower than tau (0.1 box-heights/s)
  KEEP          a run of still frames >= 2 s, or no area box in at least half of the frames (glare, debris, a car YOLO
                cannot box: the queue's job), otherwise DROP (everything in the area keeps moving: passing traffic)
Scored like check_queue_models.py: items per hour, labelled items that are real, real events added beyond YOLO.

    .venv-vjepa/bin/python experiments/deployment_tests/queue_flow.py
Writes experiments/deployment_tests/queue_flow_results.md
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("RCS_DATASET", "railway_crossing_stops_v4")
os.environ.setdefault("RCS_ZONES", "drawn"); os.environ.setdefault("RCS_CLOSE", "area"); os.environ.setdefault("RCS_AREA_THR", "0.10")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.argv = [sys.argv[0]]
sys.path.insert(0, str(ROOT / "experiments" / "vjepa_normal"))
import classifiers as C  # noqa: E402

Z, A = C.Z, C.A
EP = A.EP
FLOW = ROOT / "data" / "flow"
TAU, RUN_S, NOBOX = 0.1, 2.0, 0.5


def area_boxes(rec, frame, fl):
    """speeds (box-heights/s) of the boxes whose bottom quarter touches rail zone + too-close areas"""
    rail = EP.zone(rec)[0] > 0; appr = EP.approach(rec) > 0
    out = []
    for (x1, y1, x2, y2, cls, conf), st in zip(frame["boxes"], fl["b"]):
        fh = max(1.0, y2 - y1); fy1 = int(np.clip(y2 - 0.25 * fh, 0, 719)); fy2 = int(np.clip(y2, fy1 + 1, 720))
        fx1 = int(np.clip(x1, 0, 1279)); fx2 = int(np.clip(x2, fx1 + 1, 1280))
        if (rail[fy1:fy2, fx1:fx2] | appr[fy1:fy2, fx1:fx2]).any():
            out.append(np.nan if st[1] is None else st[1] / fh)
    return out


def decide(rec, a, b, fy, fl, method):
    ts = [k for k, f in enumerate(fy) if a <= f["t"] <= b]
    if not ts:
        return True, "no frames"
    still, nobox = [], 0
    for k in ts:
        v = [x for x in area_boxes(rec, fy[k], fl[k]) if np.isfinite(x)]
        if not v:
            nobox += 1; still.append(False)
        else:
            still.append(min(v) < TAU)
    if nobox >= NOBOX * len(ts):
        return True, "no vehicle box"
    run = best = 0
    for s in still:
        run = run + 1 if s else 0; best = max(best, run)
    return best * 0.2 >= RUN_S, f"longest still run {best * 0.2:.1f} s"


def main() -> int:
    segl = [{"recording": s["recording"], "cls": Z.cls_of(s["sublabel"]), "start": float(s["event_start_s"]), "end": float(s["event_end_s"])}
            for s in csv.DictReader(open(C.DS / "annotations" / "segments.csv"))]
    hours = sum(float(x["duration_s"]) for x in csv.DictReader(open(C.DS / "annotations" / "recordings.csv"))) / 3600
    recs = sorted(p.stem for p in (ROOT / "data" / "vjepa_normal" / "scores_e32").glob("*.npz"))
    e8 = C.e8_alarms(recs)
    pos = [s for s in segl if s["cls"] in ("on", "close")]
    yolo = {i for i, s in enumerate(pos) if any(A.overlaps(x, y, s["start"], s["end"]) for x, y in e8[s["recording"]])}
    items = []
    for r in recs:
        K = np.load(ROOT / "data" / "vjepa_normal" / "scores_e32" / f"{r}.npz"); t = np.load(Z.FE / f"{r}.npz")["t"]
        for a, b in C.stretches(t, Z.persist(K["kNN_k50"][:, None]) >= 0.6):
            if not any(A.overlaps(a, b, x, y, 1.0) for x, y in e8[r]):
                items.append((r, a, b))
    fy = {r: json.loads((A.WORK / "yolo_full" / f"{r}.json").read_text())["frames"] for r in recs}
    L = ["# E40: optical flow as a filter for the CHECK queue", "",
         f"CHECK items: kNN k=50 / 0.6, no YOLO + geometry alarm (hand-drawn zones, E39) within 1 s. {len(pos)} alarm-worthy "
         f"clips; YOLO + geometry catches {len(yolo)} ({len(yolo) / len(pos):.2f}).", "",
         "| Queue | Items / h | Labelled items that are real | Real events added beyond YOLO | Recall with the queue |",
         "|---|---|---|---|---|"]

    def describe(sel):
        n = real = false = 0
        for r, a, b in sel:
            n += 1
            hit = {s["cls"] for s in segl if s["recording"] == r and A.overlaps(a, b, s["start"], s["end"])} - {None}
            real += bool(hit & {"on", "close"}); false += bool(hit) and not hit & {"on", "close"}
        add = {i for i, s in enumerate(pos) if any(rr == s["recording"] and A.overlaps(a, b, s["start"], s["end"]) for rr, a, b in sel)} - yolo
        return f"| {{}} | {n / hours:.1f} | {real / max(1, real + false):.0%} ({real}/{real + false}) | +{len(add)} | {len(yolo | add) / len(pos):.2f} |", add

    row, add_all = describe(items); L.append(row.format("kNN queue, no flow"))
    reasons = {}
    for method in ("raft", "farneback"):
        if not all((FLOW / method / f"{r}.json").exists() for r in recs):
            continue
        fl = {r: json.loads((FLOW / method / f"{r}.json").read_text())["frames"] for r in recs}
        keep = []
        for r, a, b in items:
            k, why = decide(r, a, b, fy[r], fl[r], method)
            reasons.setdefault(method, []).append(why if k else "dropped: " + why)
            if k:
                keep.append((r, a, b))
        row, add = describe(keep)
        L.append(row.format(f"kNN queue + {method} filter (drop if everything in the area keeps moving)"))
        lost = add_all - add
        L.append(f"| (events lost by the {method} filter: {len(lost)}) | | | | |")
    L.append("")
    for m, rs in reasons.items():
        from collections import Counter
        c = Counter("dropped" if x.startswith("dropped") else ("kept: no vehicle box" if x == "no vehicle box" else "kept: still vehicle") for x in rs)
        L.append(f"- {m}: " + ", ".join(f"{k} {v}" for k, v in c.items()))
    text = "\n".join(L)
    p = HERE / "queue_flow_results.md"
    old = p.read_text() if p.exists() else ""
    notes = "\n## What it shows" + old.split("\n## What it shows", 1)[1] if "\n## What it shows" in old else ""
    p.write_text(text + "\n" + notes)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
