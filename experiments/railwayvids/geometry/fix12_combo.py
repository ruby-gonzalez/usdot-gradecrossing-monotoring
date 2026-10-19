"""E19: fixes 1 and 2 together (better ground contact + redrawn zones), compared with E8 and with each fix alone.

Footprints (fix 1):  box = bottom quarter of the stop's median box (E8)
                     trunc = bottom quarter, bottom half if the box touches the bottom image edge
                     mask f = bottom fraction f of the YOLO11m-seg mask (median over 3 frames of the stop;
                              box fallback when no mask matches)
Zones (fix 2):       old = E8 zones; new = rail zone drawn by S. Chuprov (data/zones_v2)
"Too close":         dist = footprint within 0.75 heights of the rail zone (E8 rule)
                     areas = footprint overlaps a drawn too-close area by >= 5 %
E8 detections and stop grouping (IoU >= 0.5); continuous 3.8 h, scored as E8.

Masks are stored this time (data/railwayvids_work/seg_masks.pkl.gz: per stop, 3 frames of box + mask crop), so
any zone can be evaluated without re-running segmentation.

    .venv-vjepa/bin/python experiments/railwayvids/geometry/fix12_combo.py
Writes fix12_results.md
"""

from __future__ import annotations

import csv
import gzip
import json
import os
import pickle
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.argv = [sys.argv[0]]
sys.path.insert(0, str(HERE))
import error_audit as A  # noqa: E402
import fix1_footprint as F1  # noqa: E402
import fix2_zones as Z  # noqa: E402

STORE = A.WORK / "seg_masks.pkl.gz"
HOURS = 226.2 / 60


def key(r, c):
    return f"{r}|{c['start']:.2f}|{c['last']:.2f}"


def load_store():
    if not STORE.exists():
        return {}
    with gzip.open(STORE, "rb") as f:
        return pickle.load(f)


def save_store(store):
    tmp = STORE.with_suffix(".tmp")
    with gzip.open(tmp, "wb") as f:              # closing the file flushes it
        pickle.dump(store, f)
    tmp.replace(STORE)


def needs_mask(r, c, near):
    """Stops whose bottom half comes near the old zone, the new rail zone or a too-close area."""
    if c["dur"] < A.STAT:
        return False
    x1, y1, x2, y2 = c["box"]
    sl = (slice(int(np.clip(y2 - 0.5 * (y2 - y1), 0, 719)), int(np.clip(y2, 1, 720))), slice(int(np.clip(x1, 0, 1279)), int(np.clip(x2, 1, 1280))))
    return c["dist"] <= 2.0 or bool(near[sl].any())


def collect_masks(recs, cl, zm):
    store = load_store()
    todo = []
    for r in recs:
        nm, _, appr = zm[r]
        near = cv2.dilate(((nm > 0) | (appr > 0)).astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
        todo += [(r, c) for c in cl[r] if needs_mask(r, c, near) and key(r, c) not in store]
    if todo:
        try:
            import certifi
            os.environ.setdefault("SSL_CERT_FILE", certifi.where())
        except ImportError:
            pass
        from ultralytics import YOLO
        model = YOLO(str(ROOT / "weights" / "yolo11m-seg.pt"))
        caps = {}
        for i, (r, c) in enumerate(todo):
            if r not in caps:
                site, name = r.split("_", 1)
                caps[r] = cv2.VideoCapture(str(A.RAW / site / "unclipped" / f"{name}.MP4"))
            cap = caps[r]; fps = cap.get(cv2.CAP_PROP_FPS) or 30
            frames = []
            for t in np.linspace(c["start"] + 0.5, c["last"] - 0.5, 3):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps)); ok, img = cap.read()
                if not ok:
                    continue
                out = model.predict(img, imgsz=960, conf=0.25, verbose=False, retina_masks=True, device="mps", classes=[2, 3, 5, 7])[0]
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
                bx = [int(np.floor(boxes[j][0])), int(np.floor(boxes[j][1])), int(np.ceil(boxes[j][2])), int(np.ceil(boxes[j][3]))]
                bx = [max(0, bx[0]), max(0, bx[1]), min(1280, bx[2]), min(720, bx[3])]
                crop = mk[bx[1]:bx[3], bx[0]:bx[2]]
                frames.append((bx, crop.shape, np.packbits(crop)))
            store[key(r, c)] = frames
            if (i + 1) % 200 == 0:
                print(f"seg {i + 1}/{len(todo)}", flush=True)
                save_store(store)
        save_store(store)
    return store


def footprint_pixels(c, store, r, fam, f):
    """List (one per frame) of (ys, xs, height) footprint pixels; box footprints give one entry."""
    if fam == "mask":
        out = []
        for bx, shape, bits in store.get(key(r, c), []):
            m = np.unpackbits(bits)[:shape[0] * shape[1]].reshape(shape).astype(bool)
            ys, xs = np.nonzero(m)
            if len(ys) < 20:
                continue
            h = bx[3] - bx[1]
            sel = ys >= ys.max() - f * h
            out.append((ys[sel] + bx[1], xs[sel] + bx[0], float(h)))
        if out:
            return out
        fam, f = "box", 0.25
    x1, y1, x2, y2 = c["box"]
    if fam == "trunc":
        f = 0.5 if y2 >= 714 else 0.25
    fh = max(1.0, y2 - y1)
    fy1 = int(np.clip(y2 - f * fh, 0, 719)); fy2 = int(np.clip(y2, fy1 + 1, 720))
    fx1 = int(np.clip(x1, 0, 1279)); fx2 = int(np.clip(x2, fx1 + 1, 1280))
    ys, xs = np.mgrid[fy1:fy2, fx1:fx2]
    return [(ys.ravel(), xs.ravel(), fh)]


def decide(pix, rail, dt, appr, close_rule):
    ov = np.median([float((rail[ys, xs] > 0).mean()) for ys, xs, h in pix])
    if ov >= 0.05:
        return "on"
    if close_rule == "dist":
        d = np.median([float(dt[ys, xs].min()) / h for ys, xs, h in pix])
        return "close" if d <= A.CLOSE else None
    a = np.median([float((appr[ys, xs] > 0).mean()) for ys, xs, h in pix])
    return "close" if a >= 0.05 else None


def main() -> int:
    segs = []
    for s in csv.DictReader(open(A.DS / "annotations" / "segments.csv")):
        sub = s["sublabel"]
        cls = "on" if sub in A.ON else "close" if sub in A.CLOSE_SUB else "safe" if sub in A.SAFE else None
        segs.append({"recording": s["recording"], "cls": cls, "start": float(s["event_start_s"]), "end": float(s["event_end_s"])})
    recs = sorted(p.stem for p in (A.WORK / "yolo_full").glob("*.json"))
    cl = {r: A.clusters(r, json.loads((A.WORK / "yolo_full" / f"{r}.json").read_text())["frames"]) for r in recs}
    zm = {r: Z.masks(json.loads((Z.Z2 / f"{r}.json").read_text())) for r in recs}
    store = collect_masks(recs, cl, zm)
    variants = [  # (name, footprint family, fraction, zone, too-close rule)
        ("E8: box, old zone, distance", "box", 0.25, "old", "dist"),
        ("fix 1: cut-off-box rule, old zone", "trunc", None, "old", "dist"),
        ("fix 1: mask 1/4, old zone", "mask", 0.25, "old", "dist"),
        ("fix 1: mask 1/2, old zone", "mask", 0.5, "old", "dist"),
        ("fix 2a: box, new rail zone, distance", "box", 0.25, "new", "dist"),
        ("fix 2a+2b: box, new rail zone, too-close areas", "box", 0.25, "new", "areas"),
        ("1+2: cut-off-box rule, new rail zone, distance", "trunc", None, "new", "dist"),
        ("1+2: mask 1/4, new rail zone, distance", "mask", 0.25, "new", "dist"),
        ("1+2: mask 1/2, new rail zone, distance", "mask", 0.5, "new", "dist"),
        ("1+2: cut-off-box rule, new rail zone, too-close areas", "trunc", None, "new", "areas"),
        ("1+2: mask 1/4, new rail zone, too-close areas", "mask", 0.25, "new", "areas"),
        ("1+2: mask 1/2, new rail zone, too-close areas", "mask", 0.5, "new", "areas"),
    ]
    site = {s: [r for r in recs if r.startswith(s)] for s in ("10th", "bicentennial")}
    hs = {s: HOURS * len(v) / len(recs) for s, v in site.items()}
    cases = json.load(open(HERE / "error_audit_cases.json"))
    rows = {"on": [], "merged": []}
    fixes = []
    for name, fam, f, zone, rule in variants:
        ev = {}
        for r in recs:
            if zone == "old":
                rail, dt = A.zone(r)[:2]; appr = None
            else:
                rail, dt, appr = zm[r]
            ev[r] = []
            for c in cl[r]:
                if c["dur"] < A.STAT:
                    continue
                k = decide(footprint_pixels(c, store, r, fam, f), rail, dt, appr, rule)
                if k:
                    ev[r].append((c["start"] + A.STAT, c["last"], k))
        al = {pol: {r: A.merge([(a, b) for a, b, k in ev[r] if pol == "merged" or k == "on"]) for r in recs} for pol in ("on", "merged")}
        for pol in ("on", "merged"):
            a = F1.score(al[pol], segs, recs, pol, HOURS); x = {s: F1.score(al[pol], segs, site[s], pol, hs[s]) for s in site}
            rows[pol].append(f"| {name} | {a['recall']:.2f} ({a['caught']}/{a['n']}) | {a['false_h']:.1f} | {a['precision']:.2f} | {a['F1']:.2f} | "
                             f"{x['10th']['recall']:.2f} / {x['10th']['false_h']:.1f} | {x['bicentennial']['recall']:.2f} / {x['bicentennial']['false_h']:.1f} |")
        fixed, tot = Counter(), Counter()
        for k in cases:
            cat = k["checked"].split(":")[0] + " " + k["checked"].split(":")[1].strip()[:30]
            t = k["type"]
            if t == "false_alarm":
                tot["FA " + cat] += 1; fixed["FA " + cat] += not any(A.overlaps(a, b, k["start"], k["end"], 0) for a, b in al["merged"][k["recording"]])
            else:
                pol = "on" if t == "miss_on" else "merged"
                tot[f"{t} {cat}"] += 1; fixed[f"{t} {cat}"] += any(A.overlaps(a, b, k["start"], k["end"]) for a, b in al[pol][k["recording"]])
        fixes.append(f"- {name}: " + "; ".join(f"{c} {fixed[c]}/{tot[c]}" for c in sorted(tot) if fixed[c]))
    n_mask = sum(1 for v in store.values() if v)
    head = "| Variant | Recall | False/h | Precision | F1 | 10th: recall / false/h | bicentennial: recall / false/h |\n|---|---|---|---|---|---|---|"
    L = ["# E19: Fixes 1 and 2 combined", "",
         f"E8 detections and stop grouping. Masks (YOLO11m-seg, COCO, no training) for {n_mask} of {len(store)} stops near any zone. "
         "Continuous 3.8 h, scored as E8. Settings were explored on the same data, so the numbers are optimistic.", "",
         "## On-track policy", "", head, *rows["on"], "", "## Merged policy (on the tracks OR too close)", "", head, *rows["merged"], "",
         "## Audited E15 errors fixed (misses recovered / false alarms removed)", "", *fixes]
    text = "\n".join(L)
    print(text)
    (HERE / A.tagged("fix12_results.md")).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
