"""E15: where do the YOLO-geometry errors come from? (E8 setup: YOLO11n 960 px, 5 fps, all 23 recordings)

Errors audited, scored against railway_crossing_stops_v2 as in E8:
  merged misses     alarm-worthy clips (on track / too close) with no merged-policy alarm
  on-track misses   on-track clips with no on-track-policy alarm
  false alarms      merged-policy alarms that overlap only safe clips

Automatic first stage that fails, from the 5-fps detections in the clip's event window (+-1 s):
  A detector        no vehicle box within 2 box-heights of the zone in >= 70% of the frames
  B standing still  boxes near the zone, but never grouped into a >= 3 s stop (box flicker, IoU < 0.5, gaps > 1 s)
  C geometry        a >= 3 s stop exists but its footprint fails the rule (merged: > 0.75 box-heights from the
                    zone; on-track: overlap < 5 %, i.e. judged "too close")
  E too short       a qualifying stop exists but its alarm (3 s after the stop began) falls after the clip
Each case is drawn (frame in the middle of the stop, all boxes, the stop's median box and footprint, the zone)
for a visual check; the checked categories are in error_audit_checked.json.

    .venv-vjepa/bin/python experiments/railwayvids/geometry/error_audit.py
Writes error_audit.md, error_audit_cases.json and data/error_audit/*.jpg
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.argv = [sys.argv[0]]
sys.path.insert(0, str(HERE))
from evaluate_policies import iou, zone  # noqa: E402

WORK = ROOT / "data" / "railwayvids_work"
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dsconfig import DS as _DS, TAG as _TAG, tagged  # noqa: E402
DS = _DS
RAW = ROOT / "data" / "railwayvids"
OUT = ROOT / "data" / f"error_audit{_TAG}"
ON = {"on_track_full", "on_track_partial", "on_track_slow_long"}
CLOSE_SUB = {"near_foul_zone", "near_exit_side"}
SAFE = {"near_behind_stop_line", "moving_normal", "moving_slow_or_brief_stop", "moving_cross_road"}
STAT, CLOSE, MIN_IOU, MAX_GAP, TOL = 3.0, 0.75, 0.5, 1.0, 1.0


def overlaps(a0, a1, b0, b1, tol=TOL):
    return a0 <= b1 + tol and b0 <= a1 + tol


def merge(iv):
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1] + 1.0:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def geom(rec, box):
    m, dt, *_ = zone(rec)
    x1, y1, x2, y2 = box
    fh = max(1.0, y2 - y1)
    fy1 = int(np.clip(y2 - 0.25 * fh, 0, 719)); fy2 = int(np.clip(y2, fy1 + 1, 720))
    fx1 = int(np.clip(x1, 0, 1279)); fx2 = int(np.clip(x2, fx1 + 1, 1280))
    return float((m[fy1:fy2, fx1:fx2] > 0).mean()), float(dt[fy1:fy2, fx1:fx2].min()) / fh


def clusters(rec, frames):
    """E8's ID-free grouping, keeping every cluster (any duration) with its geometry."""
    active, done = [], []
    for fr in frames:
        t = fr["t"]
        still = []
        for c in active:
            (still if t - c["last"] <= MAX_GAP else done).append(c)
        active = still
        for x1, y1, x2, y2, cls, conf in fr["boxes"]:
            if cls == "person":
                continue
            b = np.array([x1, y1, x2, y2])
            best, bi = None, MIN_IOU
            for c in active:
                v = iou(c["anchor"], b)
                if v >= bi:
                    best, bi = c, v
            if best is None:
                active.append({"anchor": b, "start": t, "last": t, "boxes": [b], "times": [t], "cls": [cls]})
            else:
                best["last"] = t; best["boxes"].append(b); best["times"].append(t); best["cls"].append(cls)
    done += active
    for c in done:
        c["dur"] = c["last"] - c["start"]
        c["box"] = np.median(np.stack(c["boxes"]), axis=0)
        c["ov"], c["dist"] = geom(rec, c["box"])
        c["kind"] = "on" if c["ov"] >= 0.05 else ("close" if c["dist"] <= CLOSE else None)
        c["label"] = Counter(c["cls"]).most_common(1)[0][0]
    return done


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    segs = []
    for s in csv.DictReader(open(DS / "annotations" / "segments.csv")):
        sub = s["sublabel"]
        cls = "on" if sub in ON else "close" if sub in CLOSE_SUB else "safe" if sub in SAFE else None
        segs.append({**s, "cls": cls, "start": float(s["event_start_s"]), "end": float(s["event_end_s"])})
    recs = sorted(p.stem for p in (WORK / "yolo_full").glob("*.json"))
    frames, cl, alarms = {}, {}, {}
    for r in recs:
        frames[r] = json.loads((WORK / "yolo_full" / f"{r}.json").read_text())["frames"]
        cl[r] = clusters(r, frames[r])
        ev = [c for c in cl[r] if c["dur"] >= STAT and c["kind"]]
        alarms[r] = {"merged": merge([(c["start"] + STAT, c["last"]) for c in ev]),
                     "on": merge([(c["start"] + STAT, c["last"]) for c in ev if c["kind"] == "on"])}
    cases = []
    for policy, pos in (("merged", {"on", "close"}), ("on", {"on"})):
        for s in segs:
            if s["cls"] not in pos or any(overlaps(a, b, s["start"], s["end"]) for a, b in alarms[s["recording"]][policy]):
                continue
            r = s["recording"]
            w0, w1 = s["start"] - TOL, s["end"] + TOL
            F = [f for f in frames[r] if w0 <= f["t"] <= w1]
            near = broad = 0
            for f in F:
                rel = [geom(r, b[:4]) for b in f["boxes"] if b[4] != "person"]
                broad += any(d <= 2.0 for _, d in rel)
                near += any(o >= 0.05 or (policy == "merged" and d <= CLOSE) for o, d in rel)
            n = max(1, len(F))
            cc = [c for c in cl[r] if overlaps(c["start"], c["last"], w0, w1, 0)]
            long_ = [c for c in cc if c["dur"] >= STAT]
            qual = [c for c in long_ if (c["kind"] if policy == "merged" else c["kind"] == "on")]
            if qual:
                cat, c = "E too short (alarm after the clip)", max(qual, key=lambda c: c["dur"])
            elif long_ and any(c["dist"] <= 2.0 for c in long_):
                c = min(long_, key=lambda c: (c["dist"], -c["ov"]))
                cat = "C geometry (judged too close)" if policy == "on" and c["kind"] == "close" else "C geometry (footprint too far from zone)"
            elif broad / n >= 0.3:
                cat = "B standing still (boxes there, never a 3-s stop)"
                c = max(cc, key=lambda c: (c["dist"] <= 2.0, c["dur"]), default=None)
            else:
                cat, c = "A detector (no vehicle box near the zone)", None
            cases.append({"type": f"miss_{policy}", "segment_id": s["segment_id"], "recording": r, "sub": s["sublabel"],
                          "lighting": s["lighting"], "tags": s["tags"], "note": s["reviewer_note"], "start": s["start"],
                          "end": s["end"], "dur": s["end"] - s["start"], "auto": cat, "share_broad": broad / n,
                          "share_near": near / n, "cluster": None if c is None else
                          {"dur": round(c["dur"], 1), "ov": round(c["ov"], 3), "dist": round(c["dist"], 2), "label": c["label"],
                           "box": [round(float(v)) for v in c["box"]], "t": (c["start"] + c["last"]) / 2}})
    for r in recs:                                      # merged-policy false alarms
        for a, b in alarms[r]["merged"]:
            hit = {s["cls"] for s in segs if s["recording"] == r and overlaps(a, b, s["start"], s["end"])} - {None}
            if hit and not hit & {"on", "close"}:
                src = [c for c in cl[r] if c["dur"] >= STAT and c["kind"] and overlaps(c["start"] + STAT, c["last"], a, b, 0)]
                c = max(src, key=lambda c: (c["kind"] == "on", c["dur"]))
                s = next(s for s in segs if s["recording"] == r and overlaps(a, b, s["start"], s["end"]) and s["cls"] == "safe")
                cases.append({"type": "false_alarm", "segment_id": s["segment_id"], "recording": r, "sub": s["sublabel"],
                              "lighting": s["lighting"], "tags": s["tags"], "note": s["reviewer_note"], "start": a, "end": b,
                              "dur": b - a, "auto": f"F alarm from a {c['kind']} stop", "cluster":
                              {"dur": round(c["dur"], 1), "ov": round(c["ov"], 3), "dist": round(c["dist"], 2), "label": c["label"],
                               "box": [round(float(v)) for v in c["box"]], "t": (c["start"] + c["last"]) / 2}})
    # drawings
    for i, k in enumerate(cases):
        r = k["recording"]; site, name = r.split("_", 1)
        t = k["cluster"]["t"] if k["cluster"] else (k["start"] + k["end"]) / 2
        cap = cv2.VideoCapture(str(RAW / site / "unclipped" / f"{name}.MP4"))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * (cap.get(cv2.CAP_PROP_FPS) or 30)))
        ok, img = cap.read()
        if not ok:
            continue
        poly = np.round(np.asarray(json.loads((WORK / "zones" / f"{r}.json").read_text())["vertices"])).astype(np.int32)
        ov = img.copy(); cv2.fillPoly(ov, [poly], (0, 200, 255)); img = cv2.addWeighted(ov, 0.25, img, 0.75, 0)
        cv2.polylines(img, [poly], True, (0, 200, 255), 2)
        fr = min(frames[r], key=lambda f: abs(f["t"] - t))
        for x1, y1, x2, y2, cls, conf in fr["boxes"]:
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (90, 220, 90), 2)
        if k["cluster"]:
            x1, y1, x2, y2 = k["cluster"]["box"]
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 255), 4)
            o = img.copy(); cv2.rectangle(o, (x1, int(y2 - 0.25 * (y2 - y1))), (x2, y2), (255, 0, 255), -1)
            img = cv2.addWeighted(o, 0.45, img, 0.55, 0)
        txt = f"#{i} {k['type']} {k['segment_id']} [{k['sub']}] {k['auto'][:30]}"
        cv2.rectangle(img, (0, 0), (1280, 40), (0, 0, 0), -1)
        cv2.putText(img, txt, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imwrite(str(OUT / f"case{i:03d}.jpg"), cv2.resize(img, (640, 360)))
        k["image"] = f"case{i:03d}.jpg"
    for j in range(0, len(cases), 6):
        tiles = [cv2.imread(str(OUT / f"case{i:03d}.jpg")) for i in range(j, min(j + 6, len(cases)))]
        tiles = [t for t in tiles if t is not None]
        while len(tiles) < 6:
            tiles.append(np.zeros((360, 640, 3), np.uint8))
        cv2.imwrite(str(OUT / f"sheet{j // 6:02d}.jpg"), np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]))
    json.dump(cases, open(HERE / tagged("error_audit_cases.json"), "w"), indent=1, default=str)
    for t in ("miss_merged", "miss_on", "false_alarm"):
        g = [k for k in cases if k["type"] == t]
        print(f"\n{t}: {len(g)}")
        for cat, n in Counter(k["auto"] for k in g).most_common():
            print(f"   {n:3d}  {cat}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
