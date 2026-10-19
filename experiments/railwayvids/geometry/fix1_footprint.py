"""E16 (fix 1 of the E15 audit): a better estimate of where a stopped vehicle touches the ground.

The E8 rule uses the bottom quarter of the stop's median box as the vehicle's footprint. The audit
(E15) found 11 of 26 on-track misses where that footprint lands in front of the rails: vehicles close
to the camera, boxes cut off at the bottom of the image or tilted by perspective. Variants, all on the
E8 detections (YOLO11n 960 px, 5 fps) and the E8 stop grouping, scored exactly as E8:

  box f        bottom fraction f of the box (E8: f = 0.25)
  box trunc    f = 0.25, but f = 0.5 when the box touches the bottom image edge (vehicle partly out of view)
  seg f        YOLO11m-seg masks (COCO-pretrained, no training) on 3 frames of each stop near the zone:
               footprint = mask pixels in the bottom fraction f of the mask; median over the 3 frames;
               falls back to the box when no mask matches (IoU < 0.3)
Decision rule unchanged: on track if >= 5 % of the footprint is in the zone, too close if the footprint is
within 0.75 heights of the zone. A variant is also picked on one site and tested on the other.

    .venv-vjepa/bin/python experiments/railwayvids/geometry/fix1_footprint.py
Writes fix1_results.md; caches masks in data/railwayvids_work/seg_footprints.json
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.argv = [sys.argv[0]]
sys.path.insert(0, str(HERE))
import error_audit as A  # noqa: E402

CACHE = A.WORK / "seg_footprints.json"
FRACS = (0.25, 0.33, 0.5)
HOURS = 226.2 / 60


def foot_metrics(rec, mask_or_box, height, f):
    """Overlap with the zone and distance (in heights) of the bottom fraction f of a mask (bool HxW) or box."""
    m, dt, *_ = A.zone(rec)
    if isinstance(mask_or_box, np.ndarray) and mask_or_box.ndim == 2:
        ys, xs = np.nonzero(mask_or_box)
        if len(ys) < 20:
            return None
        y2 = ys.max(); sel = ys >= y2 - f * height
        ys, xs = ys[sel], xs[sel]
        return float((m[ys, xs] > 0).mean()), float(dt[ys, xs].min()) / max(1.0, height)
    x1, y1, x2, y2 = mask_or_box
    fh = max(1.0, y2 - y1)
    fy1 = int(np.clip(y2 - f * fh, 0, 719)); fy2 = int(np.clip(y2, fy1 + 1, 720))
    fx1 = int(np.clip(x1, 0, 1279)); fx2 = int(np.clip(x2, fx1 + 1, 1280))
    return float((m[fy1:fy2, fx1:fx2] > 0).mean()), float(dt[fy1:fy2, fx1:fx2].min()) / fh


def seg_cache(recs, cl):
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    todo = [(r, c) for r in recs for c in cl[r] if c["dur"] >= A.STAT and c["dist"] <= 2.0 and key(r, c) not in cache]
    if todo:
        try:
            import certifi
            os.environ.setdefault("SSL_CERT_FILE", certifi.where())
        except ImportError:
            pass
        from ultralytics import YOLO
        model = YOLO(str(ROOT / "weights" / "yolo11m-seg.pt") if (ROOT / "weights" / "yolo11m-seg.pt").exists() else "yolo11m-seg.pt")
        caps = {}
        for i, (r, c) in enumerate(todo):
            if r not in caps:
                site, name = r.split("_", 1)
                caps[r] = cv2.VideoCapture(str(A.RAW / site / "unclipped" / f"{name}.MP4"))
            cap = caps[r]; fps = cap.get(cv2.CAP_PROP_FPS) or 30
            res = {f: [] for f in FRACS}
            for t in np.linspace(c["start"] + 0.5, c["last"] - 0.5, 3):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps)); ok, img = cap.read()
                if not ok:
                    continue
                out = model.predict(img, imgsz=960, conf=0.25, verbose=False, retina_masks=True,
                                    device="mps", classes=[2, 3, 5, 7])[0]
                if out.masks is None:
                    continue
                boxes = out.boxes.xyxy.cpu().numpy()
                ious = [A.iou(c["box"], b) for b in boxes]
                j = int(np.argmax(ious)) if ious else -1
                if j < 0 or ious[j] < 0.3:
                    continue
                mk = out.masks.data[j].cpu().numpy() > 0.5
                if mk.shape != (720, 1280):
                    mk = cv2.resize(mk.astype(np.uint8), (1280, 720), interpolation=cv2.INTER_NEAREST) > 0
                h = float(boxes[j][3] - boxes[j][1])
                for f in FRACS:
                    v = foot_metrics(r, mk, h, f)
                    if v:
                        res[f].append(v)
            cache[key(r, c)] = {str(f): ([float(np.median([v[0] for v in res[f]])), float(np.median([v[1] for v in res[f]]))]
                                         if res[f] else None) for f in FRACS}
            if (i + 1) % 100 == 0:
                print(f"seg {i + 1}/{len(todo)}", flush=True)
                CACHE.write_text(json.dumps(cache))
        CACHE.write_text(json.dumps(cache))
    return cache


def key(r, c):
    return f"{r}|{c['start']:.2f}|{c['last']:.2f}"


def decide(ov, dist):
    return "on" if ov >= 0.05 else ("close" if dist <= A.CLOSE else None)


def kinds(variant, r, cl, cache):
    out = []
    for c in cl[r]:
        if c["dur"] < A.STAT:
            continue
        fam, f = variant
        if fam == "box":
            ov, d = foot_metrics(r, c["box"], 0, f)
        elif fam == "trunc":
            ov, d = foot_metrics(r, c["box"], 0, 0.5 if c["box"][3] >= 714 else 0.25)
        else:
            s = cache.get(key(r, c), {}).get(str(f))
            ov, d = s if s else foot_metrics(r, c["box"], 0, f)
        k = decide(ov, d)
        if k:
            out.append((c["start"] + A.STAT, c["last"], k))
    return out


def score(alarms, segs, recs, policy, hours):
    pos = {"on"} if policy == "on" else {"on", "close"}
    real = false = 0
    for r in recs:
        for a, b in alarms[r]:
            hit = {s["cls"] for s in segs if s["recording"] == r and A.overlaps(a, b, s["start"], s["end"])} - {None}
            real += bool(hit & pos); false += bool(hit) and not hit & pos
    P = [s for s in segs if s["recording"] in recs and s["cls"] in pos]
    caught = sum(any(A.overlaps(a, b, s["start"], s["end"]) for a, b in alarms[s["recording"]]) for s in P)
    rec_, prec = caught / max(1, len(P)), real / max(1, real + false)
    return {"recall": rec_, "caught": caught, "n": len(P), "false_h": false / hours, "precision": prec,
            "F1": 2 * rec_ * prec / max(1e-9, rec_ + prec)}


def main() -> int:
    segs = []
    import csv
    for s in csv.DictReader(open(A.DS / "annotations" / "segments.csv")):
        sub = s["sublabel"]
        cls = "on" if sub in A.ON else "close" if sub in A.CLOSE_SUB else "safe" if sub in A.SAFE else None
        segs.append({"recording": s["recording"], "site": s["site"], "cls": cls,
                     "start": float(s["event_start_s"]), "end": float(s["event_end_s"])})
    recs = sorted(p.stem for p in (A.WORK / "yolo_full").glob("*.json"))
    cl = {r: A.clusters(r, json.loads((A.WORK / "yolo_full" / f"{r}.json").read_text())["frames"]) for r in recs}
    cache = seg_cache(recs, cl)
    n_seg = sum(1 for v in cache.values() if v.get("0.25"))
    variants = [("box", 0.25), ("box", 0.33), ("box", 0.5), ("trunc", None), ("seg", 0.25), ("seg", 0.33), ("seg", 0.5)]
    names = {("box", 0.25): "box, bottom 1/4 (E8)", ("box", 0.33): "box, bottom 1/3", ("box", 0.5): "box, bottom 1/2",
             ("trunc", None): "box 1/4; 1/2 if cut off at the image bottom", ("seg", 0.25): "mask, bottom 1/4",
             ("seg", 0.33): "mask, bottom 1/3", ("seg", 0.5): "mask, bottom 1/2"}
    site_recs = {s: [r for r in recs if r.startswith(s)] for s in ("10th", "bicentennial")}
    hrs = {s: HOURS * len(v) / len(recs) for s, v in site_recs.items()}
    res = {}
    for v in variants:
        ev = {r: kinds(v, r, cl, cache) for r in recs}
        for pol in ("on", "merged"):
            al = {r: A.merge([(a, b) for a, b, k in ev[r] if pol == "merged" or k == "on"]) for r in recs}
            res[(v, pol, "all")] = score(al, segs, recs, pol, HOURS)
            for s, rr in site_recs.items():
                res[(v, pol, s)] = score(al, segs, rr, pol, hrs[s])
    L = ["# E16: Fix 1 - where the stopped vehicle touches the ground", "",
         f"E8 detections and stop grouping; only the footprint changes. Masks from YOLO11m-seg (COCO, no training) for "
         f"{n_seg} of {len(cache)} stops near the zone (the rest fall back to the box). Continuous 3.8 h, scored as E8.", ""]
    for pol, title in (("on", "On-track policy (ALARM only on the tracks)"), ("merged", "Merged policy (on the tracks OR too close)")):
        L += [f"## {title}", "", "| Footprint | Recall | False/h | Precision | F1 | 10th: recall / false/h | bicentennial: recall / false/h |",
              "|---|---|---|---|---|---|---|"]
        for v in variants:
            a, t, b = res[(v, pol, "all")], res[(v, pol, "10th")], res[(v, pol, "bicentennial")]
            L.append(f"| {names[v]} | {a['recall']:.2f} ({a['caught']}/{a['n']}) | {a['false_h']:.1f} | {a['precision']:.2f} | {a['F1']:.2f} | "
                     f"{t['recall']:.2f} / {t['false_h']:.1f} | {b['recall']:.2f} / {b['false_h']:.1f} |")
        L.append("")
        for fam in ("box", "seg"):
            fv = [v for v in variants if v[0] == fam]
            for tr, te in (("10th", "bicentennial"), ("bicentennial", "10th")):
                best = max(fv, key=lambda v: res[(v, pol, tr)]["F1"])
                x = res[(best, pol, te)]; e8 = res[(("box", 0.25), pol, te)]
                L.append(f"- {fam}: picked on {tr} -> {names[best]}; on {te}: recall {x['recall']:.2f} vs E8 {e8['recall']:.2f}, "
                         f"false/h {x['false_h']:.1f} vs E8 {e8['false_h']:.1f}")
        L.append("")
    text = "\n".join(L)
    print(text)
    (HERE / A.tagged("fix1_results.md")).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
