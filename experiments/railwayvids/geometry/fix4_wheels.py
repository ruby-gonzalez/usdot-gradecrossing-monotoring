"""E35 (fix 4): wheels as the footprint. Where a stopped vehicle touches the road = the bottom of its visible wheels.

E8/E16 take the bottom quarter of the (axis-aligned) box as the footprint. For a vehicle seen at an angle, or cut off by
the image edge, that strip covers the body, not the ground contact. Here a zero-shot wheel detector looks at each stop:
  stops        E8 stop clusters (YOLO11n 960 px, 5 fps, >= 3 s, within 2 box-heights of the zone), as E16
  frames       3 per stop (as E16), cropped around the stop's median box (+25% each side)
  detector     Grounding DINO (IDEA-Research/grounding-dino-base), prompt "wheel. tire.", run on a Colab GPU
  wheels       detections whose centre lies inside the vehicle box (+5%), in its lower 70%, width <= 60% of the box;
               merged across classes (IoU >= 0.5)
  footprint    the bottom 20% of every kept wheel box (the tyre's contact with the road), pixels in full-frame coords
Variants (decision rule unchanged: on the tracks if >= 5% of the footprint is in the rail zone, too close if the footprint
is within 0.75 vehicle heights of it; scored exactly as E8/E16):
  box (E8)            bottom 1/4 of the box
  wheels, score >= s  wheel footprint, median over the 3 frames; the box when no wheel is found (s = 0.25 / 0.30 / 0.35)
  wheels or box       alarm-worthy if either footprint says so (keeps E8's alarms)

    .venv-vjepa/bin/python experiments/railwayvids/geometry/fix4_wheels.py --prepare     # crops + Colab worker
    (Colab)  see run_colab() below, or: --colab  (uses .venv-colab/colab)
    .venv-vjepa/bin/python experiments/railwayvids/geometry/fix4_wheels.py --score
    ... --score --dets detections_yolo.json --tag _yolo --thrs 0.25,0.4,0.55     # another detector (E37)
Writes data/wheels/{stops.json,crops.zip,detections.json}, fix4_results.md (fix4_results<tag>.md)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARGS = list(sys.argv[1:]); sys.argv = [sys.argv[0]]
os.environ.setdefault("RCS_DATASET", "railway_crossing_stops_v4")          # score on v4 unless told otherwise
sys.path.insert(0, str(HERE))
import error_audit as A  # noqa: E402
import fix1_footprint as F1  # noqa: E402

OUT = ROOT / "data" / "wheels"
PAD = 0.25
THRS = (0.25, 0.30, 0.35)
DETS = ARGS[ARGS.index("--dets") + 1] if "--dets" in ARGS else "detections.json"
TAG = ARGS[ARGS.index("--tag") + 1] if "--tag" in ARGS else ""
if "--thrs" in ARGS:
    THRS = tuple(float(x) for x in ARGS[ARGS.index("--thrs") + 1].split(","))

WORKER = r'''
import json, sys, time, zipfile, torch
from pathlib import Path
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
z = zipfile.ZipFile("/content/crops.zip"); names = sorted(n for n in z.namelist() if n.endswith(".jpg"))
mid = "IDEA-Research/grounding-dino-base"
proc = AutoProcessor.from_pretrained(mid); model = AutoModelForZeroShotObjectDetection.from_pretrained(mid).cuda().eval().half()
out, tic, B = {}, time.time(), 8
for i in range(0, len(names), B):
    ims = [Image.open(z.open(n)).convert("RGB") for n in names[i:i + B]]
    inp = proc(images=ims, text=["a wheel. a tire."] * len(ims), return_tensors="pt").to("cuda")
    inp["pixel_values"] = inp["pixel_values"].half()
    with torch.no_grad():
        o = model(**inp)
    o.logits = o.logits.float(); o.pred_boxes = o.pred_boxes.float()
    rs = proc.post_process_grounded_object_detection(o, inp.input_ids, threshold=0.15, text_threshold=0.15,
                                                     target_sizes=[im.size[::-1] for im in ims])
    for n, r in zip(names[i:i + B], rs):
        out[n] = [[round(v, 1) for v in b] + [round(float(s), 3), str(l)] for b, s, l in
                  zip(r["boxes"].tolist(), r["scores"].tolist(), r.get("text_labels", r.get("labels")))]
    if i % 400 == 0:
        print(i, len(names), f"{time.time() - tic:.0f} s", flush=True)
json.dump(out, open("/content/detections.json", "w"))
print("done", len(out), f"{time.time() - tic:.0f} s")
'''


def stops():
    recs = sorted(p.stem for p in (A.WORK / "yolo_full").glob("*.json"))
    cl = {r: A.clusters(r, json.loads((A.WORK / "yolo_full" / f"{r}.json").read_text())["frames"]) for r in recs}
    return recs, cl


def prepare() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    recs, cl = stops()
    meta = {}
    with zipfile.ZipFile(OUT / "crops.zip", "w", zipfile.ZIP_STORED) as zf:
        for r in recs:
            site, name = r.split("_", 1)
            cap = cv2.VideoCapture(str(A.RAW / site / "unclipped" / f"{name}.MP4")); fps = cap.get(cv2.CAP_PROP_FPS) or 30
            for c in cl[r]:
                if c["dur"] < A.STAT or c["dist"] > 2.0:
                    continue
                k = F1.key(r, c)
                x1, y1, x2, y2 = c["box"]; w, h = x2 - x1, y2 - y1
                cx1, cy1 = int(max(0, x1 - PAD * w)), int(max(0, y1 - PAD * h))
                cx2, cy2 = int(min(1280, x2 + PAD * w)), int(min(720, y2 + PAD * h))
                files = []
                for j, t in enumerate(np.linspace(c["start"] + 0.5, c["last"] - 0.5, 3)):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps)); ok, img = cap.read()
                    if not ok:
                        continue
                    crop = img[cy1:cy2, cx1:cx2]
                    s = 1.0 if max(crop.shape[:2]) >= 400 else 400 / max(crop.shape[:2])   # small, far vehicles: upsample
                    if s != 1.0:
                        crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
                    fn = f"s{len(meta):05d}_{j}.jpg"
                    zf.writestr(fn, cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes())
                    files.append({"file": fn, "t": float(t), "scale": s})
                meta[f"s{len(meta):05d}"] = {"key": k, "recording": r, "box": [float(v) for v in c["box"]],
                                             "crop": [cx1, cy1, cx2, cy2], "frames": files}
    (OUT / "stops.json").write_text(json.dumps(meta))
    (OUT / "worker.py").write_text(WORKER)
    print(len(meta), "stops,", sum(len(m["frames"]) for m in meta.values()), "crops,",
          f"{(OUT / 'crops.zip').stat().st_size / 1e6:.0f} MB")
    return 0


def run_colab() -> int:
    C = str(ROOT / ".venv-colab" / "colab")
    sh = lambda *a: subprocess.run([C, *a], check=True)
    sh("new", "-s", "wheels", "--gpu", "T4")
    try:
        sh("upload", "-s", "wheels", str(OUT / "crops.zip"), "/content/crops.zip")
        sh("upload", "-s", "wheels", str(OUT / "worker.py"), "/content/worker.py")
        sh("exec", "-s", "wheels", "-f", str(OUT / "worker.py"))
        sh("download", "-s", "wheels", "/content/detections.json", str(OUT / "detections.json"))
    finally:
        sh("stop", "-s", "wheels")
    return 0


# ------------------------------------------------------------------ scoring
def wheel_metrics(stop, dets, thr):
    """(overlap, distance) of the wheel footprint for one stop (median over frames), or None if no wheel."""
    x1, y1, x2, y2 = stop["box"]; bw, bh = x2 - x1, y2 - y1
    cx1, cy1 = stop["crop"][:2]
    per = []
    for fr in stop["frames"]:
        ws = []
        for bx1, by1, bx2, by2, s, _ in dets.get(fr["file"], []):
            if s < thr:
                continue
            bx1, by1, bx2, by2 = (v / fr["scale"] for v in (bx1, by1, bx2, by2))
            bx1, bx2, by1, by2 = bx1 + cx1, bx2 + cx1, by1 + cy1, by2 + cy1
            mx, my = (bx1 + bx2) / 2, (by1 + by2) / 2
            if not (x1 - 0.05 * bw <= mx <= x2 + 0.05 * bw and y1 + 0.3 * bh <= my <= y2 + 0.05 * bh):
                continue
            if bx2 - bx1 > 0.6 * bw:
                continue
            if any(A.iou(np.array([bx1, by1, bx2, by2]), np.array(w)) >= 0.5 for w in ws):
                continue
            ws.append([bx1, by1, bx2, by2])
        if not ws:
            continue
        ys, xs = [], []
        for bx1, by1, bx2, by2 in ws:
            fy1 = int(np.clip(by2 - 0.2 * (by2 - by1), 0, 719)); fy2 = int(np.clip(by2, fy1 + 1, 720))
            fx1 = int(np.clip(bx1, 0, 1279)); fx2 = int(np.clip(bx2, fx1 + 1, 1280))
            yy, xx = np.mgrid[fy1:fy2, fx1:fx2]; ys.append(yy.ravel()); xs.append(xx.ravel())
        ys, xs = np.concatenate(ys), np.concatenate(xs)
        ov, d = A.EP.foot_px(stop["recording"], ys, xs, bh)          # current zone setting (evaluate_policies)
        per.append((ov, d, len(ws)))
    if not per:
        return None
    return float(np.median([p[0] for p in per])), float(np.median([p[1] for p in per])), float(np.median([p[2] for p in per]))


def score() -> int:
    import csv
    meta = json.loads((OUT / "stops.json").read_text()); dets = json.loads((OUT / DETS).read_text())
    by_key = {v["key"]: v for v in meta.values()}
    segs = []
    for s in csv.DictReader(open(A.DS / "annotations" / "segments.csv")):
        sub = s["sublabel"]
        cls = "on" if sub in A.ON else "close" if sub in A.CLOSE_SUB else "safe" if sub in A.SAFE else None
        segs.append({"recording": s["recording"], "site": s["site"], "cls": cls, "start": float(s["event_start_s"]), "end": float(s["event_end_s"])})
    recs, cl = stops()
    site_recs = {s: [r for r in recs if r.startswith(s)] for s in ("10th", "bicentennial")}
    hrs = {s: F1.HOURS * len(v) / len(recs) for s, v in site_recs.items()}
    found = {thr: 0 for thr in THRS}; nwheels = {thr: [] for thr in THRS}
    variants = [("box (E8)", None, False)] + [(f"wheels, score >= {t:.2f} (box if none)", t, False) for t in THRS] + \
               [(f"wheels or box, score >= {t:.2f}", t, True) for t in THRS]
    res = {}
    wm_cache = {}
    for name, thr, union in variants:
        ev = {}
        for r in recs:
            out = []
            for c in cl[r]:
                if c["dur"] < A.STAT:
                    continue
                kb = F1.decide(*F1.foot_metrics(r, c["box"], 0, 0.25))
                k = kb
                st = by_key.get(F1.key(r, c))
                if thr is not None and st is not None:
                    ck = (st["key"], thr)
                    if ck not in wm_cache:
                        wm_cache[ck] = wheel_metrics(st, dets, thr)
                    wmv = wm_cache[ck]
                    if wmv is not None:
                        kw = F1.decide(wmv[0], wmv[1])
                        if union:
                            ks = {kb, kw} - {None}
                            k = "on" if "on" in ks else ("close" if ks else None)
                        else:
                            k = kw
                if k:
                    out.append((c["start"] + A.STAT, c["last"], k))
            ev[r] = out
        for pol in ("on", "merged"):
            al = {r: A.merge([(a, b) for a, b, k in ev[r] if pol == "merged" or k == "on"]) for r in recs}
            res[(name, pol, "all")] = F1.score(al, segs, recs, pol, F1.HOURS)
            for s, rr in site_recs.items():
                res[(name, pol, s)] = F1.score(al, segs, rr, pol, hrs[s])
    for thr in THRS:
        v = [wm_cache.get((st["key"], thr)) for st in meta.values()]
        found[thr] = sum(x is not None for x in v); nwheels[thr] = [x[2] for x in v if x is not None]
    title = ("# E35: wheels as the footprint (Grounding DINO base, zero-shot, on a Colab T4)" if not TAG else
             f"# E37: wheels as the footprint, detections {DETS}")
    L = [title, "",
         f"{len(meta)} stops near the zone, 3 crops each. Stops with at least one wheel kept: " +
         ", ".join(f"score >= {t:.2f}: {found[t]} ({found[t] / len(meta):.0%}, median {np.median(nwheels[t]) if nwheels[t] else 0:.0f} wheels)" for t in THRS) +
         ". Other stops keep the E8 box footprint. Scored exactly as E8 / E16 (v4 labels, 3.8 h).", ""]
    for pol, title in (("on", "On-track policy (alarm only on the tracks)"), ("merged", "Merged policy (on the tracks or too close)")):
        L += [f"## {title}", "", "| Footprint | Recall | False/h | Precision | F1 | 10th: recall / false/h | bicentennial: recall / false/h |",
              "|---|---|---|---|---|---|---|"]
        for name, _, _ in variants:
            a = res[(name, pol, "all")]; t_ = res[(name, pol, "10th")]; b = res[(name, pol, "bicentennial")]
            L.append(f"| {name} | {a['recall']:.2f} ({a['caught']}/{a['n']}) | {a['false_h']:.1f} | {a['precision']:.2f} | {a['F1']:.2f} | "
                     f"{t_['recall']:.2f} / {t_['false_h']:.1f} | {b['recall']:.2f} / {b['false_h']:.1f} |")
        L.append("")
    text = "\n".join(L)
    out = HERE / f"fix4_results{TAG}.md"
    old = out.read_text() if out.exists() else ""
    notes = "\n## What it shows" + old.split("\n## What it shows", 1)[1] if "\n## What it shows" in old else ""
    out.write_text(text + "\n" + notes)
    print(text)
    return 0


if __name__ == "__main__":
    if "--prepare" in ARGS:
        raise SystemExit(prepare())
    if "--colab" in ARGS:
        raise SystemExit(run_colab())
    raise SystemExit(score())
