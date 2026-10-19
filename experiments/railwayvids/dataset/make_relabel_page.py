"""Adjudication page for railway_crossing_stops_v3: previous label vs Ruby's label, the final call is made on the page.

Items (conflicts first):
  conflict  segment labelled safe where an E8 stop alarms, and a stop in almost the same place (box IoU >= 0.7, same
            camera setup) is labelled on the tracks / too close somewhere else; the matching "twin" is shown next to it
  ruby      every other v2 segment Ruby relabelled (the 59 near_unspecified + the 6 unsure)

    .venv-vjepa/bin/python experiments/railwayvids/dataset/make_relabel_page.py
Writes data/railwayvids_work/relabel_v3/index.html (+ img/); the page saves relabel_v3_decisions.json
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.argv = [sys.argv[0]]
sys.path.insert(0, str(ROOT / "experiments" / "railwayvids" / "geometry"))
import error_audit as A  # noqa: E402
from evaluate_policies import iou  # noqa: E402

V2 = ROOT / "data" / "railway_crossing_stops_v2"
V3 = ROOT / "data" / "railway_crossing_stops_v3"
OUT = A.WORK / "relabel_v3"
TWIN_IOU = 0.7
SUB_TEXT = {
    "on_track_full": "On the tracks", "on_track_partial": "On the tracks (part of the vehicle)",
    "on_track_slow_long": "On the tracks (slow / ~3 s)", "near_foul_zone": "Too close (past the stop line)",
    "near_exit_side": "Too close (just after the tracks)", "near_behind_stop_line": "Safe (behind the stop line)",
    "near_unspecified": "Near (no detail)", "moving_cross_road": "Safe (on the cross road)",
    "moving_normal": "Moving traffic", "moving_slow_or_brief_stop": "Moving (slow / brief stop)",
    "debris_on_track": "Debris on the tracks", "unsure": "Unsure",
}


def cls(sub):
    return "on" if sub in A.ON else "close" if sub in A.CLOSE_SUB else "safe" if sub in A.SAFE else None


def still(rec, t, box, zone_rec, dst, color):
    site, name = rec.split("_", 1)
    cap = cv2.VideoCapture(str(A.RAW / site / "unclipped" / f"{name}.MP4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * (cap.get(cv2.CAP_PROP_FPS) or 30)))
    ok, f = cap.read()
    z = json.loads((ROOT / "data" / "zones_v2" / f"{zone_rec}.json").read_text())
    ov = f.copy()
    cv2.fillPoly(ov, [np.int32(z["rail"])], (40, 40, 230))
    for q in z["approach"]:
        cv2.fillPoly(ov, [np.int32(q)], (255, 130, 0))
    f = cv2.addWeighted(ov, 0.15, f, 0.85, 0)
    cv2.polylines(f, [np.int32(z["rail"])], True, (40, 40, 230), 2, cv2.LINE_AA)
    for q in z["approach"]:
        cv2.polylines(f, [np.int32(q)], True, (255, 130, 0), 2, cv2.LINE_AA)
    if box is not None:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(f, (x1, y1), (x2, y2), color, 4)
    cv2.imwrite(str(dst), cv2.resize(f, (800, 450), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 82])


def main() -> int:
    (OUT / "img").mkdir(parents=True, exist_ok=True)
    v2 = {s["segment_id"]: s for s in csv.DictReader(open(V2 / "annotations" / "segments.csv"))}
    rows = list(csv.DictReader(open(V3 / "annotations" / "segments.csv")))
    recs = sorted(p.stem for p in (A.WORK / "yolo_full").glob("*.json"))
    cl = {r: A.clusters(r, json.loads((A.WORK / "yolo_full" / f"{r}.json").read_text())["frames"]) for r in recs}
    setup = {r: json.loads((A.WORK / "zones" / f"{r}.json").read_text())["setup"] for r in recs}

    def stops(s):
        a, b = float(s["event_start_s"]), float(s["event_end_s"])
        return [c for c in cl[s["recording"]] if c["dur"] >= A.STAT and c["kind"] and A.overlaps(c["start"] + A.STAT, c["last"], a, b)]

    positives = [(s, c) for s in rows if cls(s["sublabel"]) in ("on", "close") for c in stops(s)]
    items = []
    for s in rows:
        st = stops(s)
        changed = s["reviewer"] != "original" and s["source"] != "multi_scan_review"
        twin = None
        if cls(s["sublabel"]) == "safe" and st:
            best = max(((iou(c["box"], pc["box"]), c, ps, pc) for c in st for ps, pc in positives
                        if setup[ps["recording"]] == setup[s["recording"]] and ps["segment_id"] != s["segment_id"]),
                       key=lambda x: x[0], default=None)
            if best and best[0] >= TWIN_IOU:
                twin = best
        if not (twin or changed):
            continue
        sid = s["segment_id"]
        old = v2.get(sid)
        prev = None
        if old:
            prev = {"label": old["label"], "sublabel": old["sublabel"], "note": old["reviewer_note"], "who": "original reviewer"}
        ruby = {"label": s["label"], "sublabel": s["sublabel"], "note": s["reviewer_note"]} if s["reviewer"] != "original" else None
        c = twin[1] if twin else (max(st, key=lambda c: c["dur"]) if st else None)
        t = (c["start"] + c["last"]) / 2 if c else (float(s["event_start_s"]) + float(s["event_end_s"])) / 2
        still(s["recording"], t, c["box"] if c else None, s["recording"], OUT / "img" / f"{sid}.jpg", (0, 0, 255))
        it = {"id": sid, "group": "conflict" if twin else "ruby", "recording": s["recording"], "lighting": s["lighting"],
              "start": float(s["event_start_s"]), "end": float(s["event_end_s"]), "clip": f"../../railway_crossing_stops_v3/{s['clip_file']}",
              "img": f"img/{sid}.jpg", "prev": prev, "ruby": ruby,
              "alarm": (f"E8 alarms: vehicle stands still {c['dur']:.0f} s, judged '{c['kind']}'" if c else "no E8 alarm")}
        if twin:
            _, _, ps, pc = twin
            tid = ps["segment_id"]
            still(ps["recording"], (pc["start"] + pc["last"]) / 2, pc["box"], ps["recording"], OUT / "img" / f"twin_{sid}.jpg", (0, 200, 0))
            it["twin"] = {"id": tid, "iou": round(float(twin[0]), 2), "img": f"img/twin_{sid}.jpg",
                          "clip": f"../../railway_crossing_stops_v3/{ps['clip_file']}", "sublabel": ps["sublabel"],
                          "note": ps["reviewer_note"], "who": "Ruby" if ps["reviewer"] != "original" else "the original reviewer",
                          "same_rec": ps["recording"] == s["recording"]}
        items.append(it)
    items.sort(key=lambda x: (x["group"] != "conflict", x["recording"], x["start"]))
    page = (HERE / "relabel_template.html").read_text()
    page = page.replace("__ITEMS__", json.dumps(items)).replace("__SUBTEXT__", json.dumps(SUB_TEXT))
    (OUT / "index.html").write_text(page)
    n_c = sum(x["group"] == "conflict" for x in items)
    print(f"{OUT / 'index.html'}: {len(items)} items ({n_c} conflicts, {len(items) - n_c} other Ruby relabels)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
