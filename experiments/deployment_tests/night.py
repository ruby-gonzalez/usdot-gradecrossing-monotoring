"""Tier 2 #6: night. (a) Track 2 night recall with other detector settings; (b) a glare filter for segmentation.

(a) The 6 night recordings, 5 fps, Track 2 rule "YOLO box bottoms" (>= 5% of the box's bottom quarter in the area),
    alert = occupied >= 3 s, gaps <= 2 s, scored against the verified truth (truth_v1). Detectors: E8 YOLO11n 960 px
    conf 0.25 (stored), YOLO11n conf 0.10, YOLO11m 960 conf 0.25, YOLO11m 1280 conf 0.25 (person, bicycle, car,
    motorcycle, bus, truck, as E8 keeps).
(b) YOLO11s-seg (the Track 2 truth model) on every hand-labelled or reviewed NIGHT second (labels by S. Chuprov).
    Occupied = >= 50 mask pixels in the area (960x540). Filters on the mask pixels inside the area:
      bright   drop pixels brighter than 225 (grey) - headlight patches and reflections are near-saturated
      conf     keep only masks with detection confidence >= 0.5
      shape    drop masks whose in-area part is flat and wide (height < 0.15 x width) - light beams on the road
      steady   the mask must also be found (>= 50 px) one second earlier and one second later
    Scored: clear night seconds wrongly called occupied, occupied night seconds found.

    .venv-vjepa/bin/python experiments/deployment_tests/night.py
Writes experiments/deployment_tests/night_results.md (detections cached in data/tier2/yolo_night/)
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.argv = [sys.argv[0]]
sys.path.insert(0, str(ROOT / "experiments" / "occupancy"))
import eval_occupancy as E  # noqa: E402

A = E.A
OUT = ROOT / "data" / "tier2" / "yolo_night"          # data folder kept its old name when the scripts moved
KEEP = {"person", "bicycle", "car", "motorcycle", "bus", "truck"}
DET = [("n960_c25", None, 960, 0.25), ("n960_c10", "yolo11n.pt", 960, 0.10), ("m960_c25", "yolo11m.pt", 960, 0.25),
       ("m1280_c25", "yolo11m.pt", 1280, 0.25)]


def video(rec):
    site, name = rec.split("_", 1)
    return cv2.VideoCapture(str(ROOT / "data" / "railwayvids" / site / "unclipped" / f"{name}.MP4"))


def run_detector(rec, weights, imgsz, conf, tag):
    p = OUT / tag / f"{rec}.json"
    if p.exists():
        return json.loads(p.read_text())["frames"]
    from ultralytics import YOLO
    w = ROOT / "weights" / weights
    m = YOLO(str(w if w.exists() else weights))
    cap = video(rec); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = int(round(fps / 5)); frames = []; k = 0
    while cap.grab():
        if k % step == 0:
            ok, f = cap.retrieve()
            if ok:
                r = m.predict(f, imgsz=imgsz, conf=conf, verbose=False, device="mps")[0]
                boxes = [[*map(lambda v: round(float(v), 1), b.xyxy[0].tolist()), m.names[int(b.cls)], round(float(b.conf), 3)]
                         for b in r.boxes if m.names[int(b.cls)] in KEEP]
                frames.append({"t": round(k / fps, 2), "boxes": boxes})
        k += 1
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"recording": rec, "frames": frames}))
    return frames


def track2_flags(rec, frames, t, mask):
    ft = np.array([f["t"] for f in frames]); out = np.zeros(len(t), bool)
    for k, x in enumerate(t):
        i = int(np.argmin(np.abs(ft - x)))
        if abs(ft[i] - x) > 0.25:
            continue
        for x1, y1, x2, y2, cls, conf in frames[i]["boxes"]:
            fy1 = y2 - 0.25 * (y2 - y1)
            sl = mask[int(max(0, fy1)):int(min(720, max(fy1 + 1, y2))), int(max(0, x1)):int(min(1280, max(x1 + 1, x2)))]
            if sl.size and (sl > 0).mean() >= 0.05:
                out[k] = True; break
    return out


def part_a(L):
    truth = json.loads((ROOT / "data" / "occupancy_gt" / "truth_v1.json").read_text())
    light = {r["recording"]: r["lighting"] for r in csv.DictReader(open(ROOT / "data" / "railway_crossing_stops_v4" / "annotations" / "recordings.csv"))}
    night = [r for r in sorted(truth) if light[r] == "night"]
    L += ["## (a) Track 2 at night: detector settings", "", f"Night recordings: {', '.join(night)}.", "",
          "| Detector | Occupied seconds found | Clear seconds flagged | Alert time covered | False alert time (min/h) |", "|---|---|---|---|---|"]
    for tag, weights, imgsz, conf in DET:
        tp = fn = fp = tn = cov = tot = fa = 0; secs = 0
        for r in night:
            frames = json.loads((A.WORK / "yolo_full" / f"{r}.json").read_text())["frames"] if weights is None else run_detector(r, weights, imgsz, conf, tag)
            t = np.array(truth[r]["t"], float); occ = truth[r]["occ"]
            f = track2_flags(r, frames, t, E.area_mask(r))
            known = np.array([v is not None for v in occ]); y = np.array([v or 0 for v in occ], bool)
            tp += (f & y & known).sum(); fn += (~f & y & known).sum(); fp += (f & ~y & known).sum(); tn += (~f & ~y & known).sum()
            ya, pa = E.alert_seq(t, y), E.alert_seq(t, f)
            cov += (ya & pa).sum(); tot += ya.sum(); fa += (~ya & pa).sum(); secs += len(t)
        L.append(f"| {tag} | {tp / (tp + fn):.2f} | {fp / (fp + tn):.0%} | {cov / tot:.0%} | {fa / 60 / (secs / 3600):.1f} |")
        print(L[-1], flush=True)
    L.append("")


def part_b(L):
    from ultralytics import YOLO
    m = YOLO(str(ROOT / "weights" / "yolo11s-seg.pt"))
    lab = {}
    for f in ("occupancy_labels.json", "occupancy_review_labels.json"):
        for x in json.load(open(ROOT / "data" / f))["labels"]:
            if x["label"] in ("occupied", "clear"):
                lab[x["id"]] = x["label"] == "occupied"
    light = {r["recording"]: r["lighting"] for r in csv.DictReader(open(ROOT / "data" / "railway_crossing_stops_v4" / "annotations" / "recordings.csv"))}
    items = [(iid, iid.rsplit("_", 1)[0], int(iid.rsplit("_", 1)[1])) for iid in lab if light[iid.rsplit("_", 1)[0]] == "night"]
    caps = {}

    def frame(rec, t):
        if rec not in caps:
            caps[rec] = video(rec)
        cap = caps[rec]; cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * (cap.get(cv2.CAP_PROP_FPS) or 30))))
        ok, f = cap.read()
        return cv2.resize(f, (960, 540), interpolation=cv2.INTER_AREA) if ok else None

    def px(img, area, filt):
        r = m.predict(img, imgsz=960, conf=0.25, verbose=False, device="mps")[0]
        if r.masks is None:
            return 0
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        tot = 0
        for mk, c in zip(r.masks.data.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            mk = cv2.resize(mk, (960, 540)) > 0.5
            inside = mk & area
            if "conf" in filt and c < 0.5:
                continue
            if "bright" in filt:
                inside &= g < 225
            if "shape" in filt and inside.any():
                ys, xs = np.nonzero(inside)
                if (ys.max() - ys.min() + 1) < 0.15 * (xs.max() - xs.min() + 1):
                    continue
            tot += int(inside.sum())
        return tot
    filters = [(), ("bright",), ("conf",), ("shape",), ("bright", "conf"), ("bright", "conf", "shape")]
    res = {f: [] for f in filters}; steady = {f: [] for f in filters}
    areas = {}
    for k, (iid, rec, t) in enumerate(items):
        if rec not in areas:
            areas[rec] = cv2.resize(E.area_mask(rec).astype(np.uint8), (960, 540), interpolation=cv2.INTER_NEAREST) > 0
        imgs = [frame(rec, t + d) for d in (-1, 0, 1)]
        for f in filters:
            vals = [px(im, areas[rec], f) if im is not None else 0 for im in imgs]
            res[f].append((lab[iid], vals[1] >= 50))
            steady[f].append((lab[iid], vals[1] >= 50 and vals[0] >= 50 and vals[2] >= 50))
        if (k + 1) % 50 == 0:
            print(f"night seconds {k + 1}/{len(items)}", flush=True)
    n_occ = sum(1 for _, y in [(i, lab[i]) for i, _, _ in items] if y); n_clr = len(items) - n_occ
    L += ["## (b) Glare filter for segmentation (YOLO11s-seg), night seconds labelled by hand", "",
          f"{len(items)} night seconds: {n_occ} occupied, {n_clr} clear.", "",
          "| Filter | Occupied found | Clear wrongly occupied | + steady over 3 s: occupied found | + steady: clear wrongly occupied |",
          "|---|---|---|---|---|"]
    for f in filters:
        def rates(rows):
            occ = [p for y, p in rows if y]; clr = [p for y, p in rows if not y]
            return np.mean(occ), np.mean(clr), sum(clr)
        a = rates(res[f]); b = rates(steady[f])
        L.append(f"| {' + '.join(f) or 'none'} | {a[0]:.2f} | {a[1]:.0%} ({a[2]}) | {b[0]:.2f} | {b[1]:.0%} ({b[2]}) |")
    L.append("")


def main() -> int:
    L = ["# Tier 2 #6: night", ""]
    part_a(L)
    part_b(L)
    text = "\n".join(L)
    print(text)
    (HERE / "night_results.md").write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
