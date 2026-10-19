"""E17 (fix 2 of the E15 audit): redrawn zones.

Input: data/zones_v2/zones_v2_drawn.json from the drawing page (experiments/railwayvids/zone_tool), one set of
polygons per camera setup, in 1280x720 pixels of that setup's anchor recording:
  rail        where a vehicle is ON the tracks (all rails, full road width incl. the far lane)
  approach*   road strips between the rails and the stop line, on lanes driving towards the tracks ("too close")
They are transferred to every recording of the setup with the ORB + RANSAC similarity of make_zones.py.

Variants, all on the E8 detections and stop grouping, scored as E8 (box footprint = bottom quarter):
  E8              old zone; on = footprint overlap >= 5 %; too close = within 0.75 box-heights of the zone
  2a new rail     new rail zone; same on / too-close rules
  2b approaches   old zone for "on"; too close = footprint overlaps an approach area >= 5 % (no box-height distance)
  2a+2b           new rail zone for "on"; approach areas for "too close"

    .venv-vjepa/bin/python experiments/railwayvids/geometry/fix2_zones.py [--drawn data/zones_v2/zones_v2_drawn.json]
Writes fix2_results.md, data/zones_v2/<recording>.json and data/zones_v2/check_<recording>.jpg
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.argv_saved = list(sys.argv)
sys.argv = [sys.argv[0]]
sys.path.insert(0, str(HERE))
import error_audit as A  # noqa: E402
import fix1_footprint as F1  # noqa: E402

Z2 = ROOT / "data" / "zones_v2"
REF = ROOT / "data" / "railwayvids_work" / "refs"
MEMBERS = {"10th_day": ["0311", "0315", "0320", "0344", "0348", "0373", "0375", "0390"], "10th_night": ["0270", "0302", "0304"],
           "bic_day": ["0009", "0015", "0017", "0022", "0053", "0350", "0383", "0384", "0385"], "bic_night": ["0064", "0066", "0069"]}
HOURS = 226.2 / 60


def transfer(drawn):
    """Anchor polygons -> every recording of the setup (similarity transform between median backgrounds)."""
    orb = cv2.ORB_create(3000)

    def gray(rec):
        g = cv2.cvtColor(cv2.imread(str(REF / f"{rec}.png")), cv2.COLOR_BGR2GRAY); g[:60] = 0
        return g
    out = {}
    for setup, d in drawn.items():
        anchor = d["anchor"]; site = anchor.split("_")[0]
        ka, da = orb.detectAndCompute(gray(anchor), None)
        for m in MEMBERS[setup]:
            rec = f"{site}_DSCF{m}"
            M = np.array([[1, 0, 0], [0, 1, 0]], np.float64)
            if rec != anchor:
                kb, db = orb.detectAndCompute(gray(rec), None)
                mt = sorted(cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db), key=lambda x: x.distance)[:600]
                src = np.float32([ka[x.queryIdx].pt for x in mt]); dst = np.float32([kb[x.trainIdx].pt for x in mt])
                est, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0)
                if est is not None and mask.sum() >= 30:
                    M = est
            tr = lambda p: cv2.transform(np.float32(p)[:, None, :], M).reshape(-1, 2).round(1).tolist()
            out[rec] = {"setup": setup, "rail": tr(d["rail"]),
                        "approach": [tr(d[k]) for k in sorted(d) if k.startswith("approach") and len(d[k]) >= 3]}
            (Z2 / f"{rec}.json").write_text(json.dumps(out[rec], indent=1))
    return out


def masks(z):
    rail = np.zeros((720, 1280), np.uint8); cv2.fillPoly(rail, [np.round(np.float32(z["rail"])).astype(np.int32)], 255)
    appr = np.zeros((720, 1280), np.uint8)
    for p in z["approach"]:
        cv2.fillPoly(appr, [np.round(np.float32(p)).astype(np.int32)], 255)
    return rail, cv2.distanceTransform(255 - rail, cv2.DIST_L2, 5), appr


def foot(box, f=0.25):
    x1, y1, x2, y2 = box
    fh = max(1.0, y2 - y1)
    fy1 = int(np.clip(y2 - f * fh, 0, 719)); fy2 = int(np.clip(y2, fy1 + 1, 720))
    fx1 = int(np.clip(x1, 0, 1279)); fx2 = int(np.clip(x2, fx1 + 1, 1280))
    return (slice(fy1, fy2), slice(fx1, fx2)), fh


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--drawn", default=str(Z2 / "zones_v2_drawn.json"))
    args = ap.parse_args(sys.argv_saved[1:])
    drawn = json.loads(Path(args.drawn).read_text())
    zones2 = transfer(drawn)
    segs = []
    for s in csv.DictReader(open(A.DS / "annotations" / "segments.csv")):
        sub = s["sublabel"]
        cls = "on" if sub in A.ON else "close" if sub in A.CLOSE_SUB else "safe" if sub in A.SAFE else None
        segs.append({"recording": s["recording"], "cls": cls, "start": float(s["event_start_s"]), "end": float(s["event_end_s"])})
    recs = sorted(p.stem for p in (A.WORK / "yolo_full").glob("*.json"))
    cl = {r: A.clusters(r, json.loads((A.WORK / "yolo_full" / f"{r}.json").read_text())["frames"]) for r in recs}
    zm = {r: masks(zones2[r]) for r in recs}
    old = {r: A.zone(r)[:2] for r in recs}

    def kind(variant, r, c):
        sl, fh = foot(c["box"])
        om, odt = old[r]; nm, ndt, appr = zm[r]
        rail_m, rail_dt = (nm, ndt) if variant in ("2a", "2a+2b") else (om, odt)
        ov = float((rail_m[sl] > 0).mean())
        if ov >= 0.05:
            return "on"
        if variant in ("E8", "2a"):
            return "close" if float(rail_dt[sl].min()) / fh <= A.CLOSE else None
        return "close" if float((appr[sl] > 0).mean()) >= 0.05 else None

    variants = ["E8", "2a", "2b", "2a+2b"]
    names = {"E8": "E8 zones (old)", "2a": "2a: new rail zone", "2b": "2b: old rail zone + too-close areas",
             "2a+2b": "2a + 2b: new rail zone + too-close areas"}
    site_recs = {s: [r for r in recs if r.startswith(s)] for s in ("10th", "bicentennial")}
    hrs = {s: HOURS * len(v) / len(recs) for s, v in site_recs.items()}
    res = {}
    for v in variants:
        ev = {r: [(c["start"] + A.STAT, c["last"], k) for c in cl[r] if c["dur"] >= A.STAT for k in [kind(v, r, c)] if k] for r in recs}
        for pol in ("on", "merged"):
            al = {r: A.merge([(a, b) for a, b, k in ev[r] if pol == "merged" or k == "on"]) for r in recs}
            res[(v, pol, "all")] = F1.score(al, segs, recs, pol, HOURS)
            for s, rr in site_recs.items():
                res[(v, pol, s)] = F1.score(al, segs, rr, pol, hrs[s])
    # which audited errors change
    cases = json.load(open(HERE / "error_audit_cases.json"))
    L = ["# E17: Fix 2 - redrawn zones", "", "Zones drawn by S. Chuprov on the anchor recording of each camera setup "
         "(`data/zones_v2/zones_v2_drawn.json`), transferred to all 23 recordings. E8 detections, stop grouping and box "
         "footprint; continuous 3.8 h, scored as E8.", ""]
    for pol, title in (("on", "On-track policy"), ("merged", "Merged policy (on the tracks OR too close)")):
        L += [f"## {title}", "", "| Zones | Recall | False/h | Precision | F1 | 10th: recall / false/h | bicentennial: recall / false/h |",
              "|---|---|---|---|---|---|---|"]
        for v in variants:
            a, t, b = res[(v, pol, "all")], res[(v, pol, "10th")], res[(v, pol, "bicentennial")]
            L.append(f"| {names[v]} | {a['recall']:.2f} ({a['caught']}/{a['n']}) | {a['false_h']:.1f} | {a['precision']:.2f} | "
                     f"{a['F1']:.2f} | {t['recall']:.2f} / {t['false_h']:.1f} | {b['recall']:.2f} / {b['false_h']:.1f} |")
        L.append("")
    for v in variants[1:]:
        ev = {r: [(c["start"] + A.STAT, c["last"], k) for c in cl[r] if c["dur"] >= A.STAT for k in [kind(v, r, c)] if k] for r in recs}
        al = {pol: {r: A.merge([(a, b) for a, b, k in ev[r] if pol == "merged" or k == "on"]) for r in recs} for pol in ("on", "merged")}
        from collections import Counter
        fixed, tot = Counter(), Counter()
        for k in cases:
            cat = k["checked"].split(":")[0] + ": " + k["checked"].split(":")[1].strip()[:55]
            if k["type"] == "false_alarm":
                tot["FA - " + cat] += 1
                fixed["FA - " + cat] += not any(A.overlaps(a, b, k["start"], k["end"], 0) for a, b in al["merged"][k["recording"]])
            else:
                pol = "on" if k["type"] == "miss_on" else "merged"
                tot[f"{k['type']} - {cat}"] += 1
                fixed[f"{k['type']} - {cat}"] += any(A.overlaps(a, b, k["start"], k["end"]) for a, b in al[pol][k["recording"]])
        L += [f"Audited errors fixed by {names[v]}: " + "; ".join(f"{c} {fixed[c]}/{tot[c]}" for c in sorted(tot) if fixed[c]), ""]
    # overlays for a visual check
    for r in recs:
        img = cv2.imread(str(REF / f"{r}.png"))
        oldp = json.loads((A.WORK / "zones" / f"{r}.json").read_text())["vertices"]
        cv2.polylines(img, [np.round(np.float32(oldp)).astype(np.int32)], True, (0, 220, 255), 1)
        cv2.polylines(img, [np.round(np.float32(zones2[r]["rail"])).astype(np.int32)], True, (0, 0, 255), 2)
        for p in zones2[r]["approach"]:
            cv2.polylines(img, [np.round(np.float32(p)).astype(np.int32)], True, (0, 160, 255), 2)
        cv2.imwrite(str(Z2 / f"check_{r}.jpg"), cv2.resize(img, (640, 360)))
    text = "\n".join(L)
    print(text)
    (HERE / A.tagged("fix2_results.md")).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
