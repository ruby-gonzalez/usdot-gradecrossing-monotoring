"""E36 step 3: 3D boxes for the stopped vehicles, and their ground footprint as the Track 1 footprint.

For every E8 stop near the zone (the 1,362 of E16 / E35), with the camera calibration of calibrate.py:
  box       a vehicle-sized cuboid on the road (by YOLO class: car 4.6 x 1.85 x 1.5 m, truck 5.6 x 2.0 x 1.9 m,
            bus 12 x 2.55 x 3.2 m, motorcycle 2.1 x 0.8 x 1.4 m), position (u, v) and heading searched so that
              its projection, clipped to the image, matches the stop's YOLO box (IoU), and
              the visible wheels (E35 detections, middle frame, score >= 0.25) lie on its bottom long edges
              (penalty 0.15 IoU per metre of mean distance)
  footprint the cuboid's bottom face (4 corners on the road)
Decision rules, scored exactly as E8 / E16 (v4 labels):
  image rule   the E8 rule on the footprint polygon in the image: on the tracks if >= 5% of it is in the rail zone,
               too close if it is within 0.75 vehicle heights of the zone (heights of the YOLO box)
  metric rule  in metres on the road: on the tracks if >= 5% of the footprint area is in the rail zone, too close if the
               footprint is within D m of the zone (D = 0.5 / 1 / 2 m; no site measurement: the scale comes from the rail
               gauge)
  or box       either the 3D footprint or E8's box footprint says so
Scale check: the camera height that makes car-sized boxes fit the car stops best (median IoU), against the rail gauge.

    .venv-vjepa/bin/python experiments/railwayvids/geometry/fix5_box3d.py [--scale-check] [--draw N]
Writes data/geometry/box3d.json, fix5_results.md, data/geometry/box3d_examples.jpg
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARGS = list(sys.argv[1:]); sys.argv = [sys.argv[0]]
os.environ.setdefault("RCS_DATASET", "railway_crossing_stops_v4")
sys.path.insert(0, str(HERE))
import calibrate as CB  # noqa: E402
import error_audit as A  # noqa: E402
import fix1_footprint as F1  # noqa: E402
import fix4_wheels as W  # noqa: E402

GEO = ROOT / "data" / "geometry"
DIMS = {"car": (4.6, 1.85, 1.5), "truck": (5.6, 2.0, 1.9), "bus": (12.0, 2.55, 3.2), "motorcycle": (2.1, 0.8, 1.4)}
LAMBDA = 0.15
DS_ = (0.5, 1.0, 2.0)


def setup_of(rec):
    return json.loads((A.WORK / "zones" / f"{rec}.json").read_text())["setup"]


def cameras():
    C = json.loads((GEO / "calibration.json").read_text())
    return {su: CB.Cam.load(v["camera"]) for su, v in C.items()}


def corners(u, v, psi, L, Wd, H):
    """(..., 8, 3) cuboid corners [u, v, z]; first 4 = bottom face in order"""
    c, s = np.cos(psi)[..., None], np.sin(psi)[..., None]
    dx = np.array([1, 1, -1, -1]) * L / 2; dy = np.array([1, -1, -1, 1]) * Wd / 2
    bu = u[..., None] + c * dx - s * dy; bv = v[..., None] + s * dx + c * dy
    z0 = np.zeros_like(bu)
    return np.concatenate([np.stack([bu, bv, z0], -1), np.stack([bu, bv, z0 + H], -1)], -2)


def project_boxes(cam, P):
    """P (N, 8, 3) -> clipped image boxes (N, 4) and validity"""
    X = cam.h * cam.n + P[..., :1] * cam.r + P[..., 1:2] * cam.s - P[..., 2:3] * cam.n
    x = X @ cam.K.T
    ok = (x[..., 2] > 1e-3).all(-1)
    xy = x[..., :2] / np.where(x[..., 2:3] > 1e-3, x[..., 2:3], 1e-3)
    b = np.stack([xy[..., 0].min(-1), xy[..., 1].min(-1), xy[..., 0].max(-1), xy[..., 1].max(-1)], -1)
    return np.stack([b[:, 0].clip(0, 1280), b[:, 1].clip(0, 720), b[:, 2].clip(0, 1280), b[:, 3].clip(0, 720)], -1), ok


def iou_many(B, b):
    ix = np.clip(np.minimum(B[:, 2], b[2]) - np.maximum(B[:, 0], b[0]), 0, None)
    iy = np.clip(np.minimum(B[:, 3], b[3]) - np.maximum(B[:, 1], b[1]), 0, None)
    inter = ix * iy
    return inter / ((B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def wheel_points(stop, dets, thr=0.25):
    fr = stop["frames"][len(stop["frames"]) // 2]
    x1, y1, x2, y2 = stop["box"]; bw, bh = x2 - x1, y2 - y1; cx1, cy1 = stop["crop"][:2]
    pts = []
    for bx1, by1, bx2, by2, s, _ in dets.get(fr["file"], []):
        if s < thr:
            continue
        bx1, by1, bx2, by2 = (v / fr["scale"] for v in (bx1, by1, bx2, by2))
        bx1, bx2, by1, by2 = bx1 + cx1, bx2 + cx1, by1 + cy1, by2 + cy1
        mx, my = (bx1 + bx2) / 2, (by1 + by2) / 2
        if x1 - 0.05 * bw <= mx <= x2 + 0.05 * bw and y1 + 0.3 * bh <= my <= y2 + 0.05 * bh and bx2 - bx1 <= 0.6 * bw:
            if not any(abs(mx - p[0]) < 0.5 * (bx2 - bx1) for p in pts):
                pts.append((mx, by2))
    return np.array(pts).reshape(-1, 2)


def wheel_dist(bot, wg):
    """bot (N, 4, 2) bottom corners (0-3 and 1-2 are the long sides), wg (M, 2) wheel contacts on the road ->
    (N,) mean distance (m) of the wheels to the nearer long bottom edge"""
    a = bot[:, [3, 1]]; b = bot[:, [0, 2]]; ab = b - a                                  # (N, 2 edges, 2)
    diff = wg[None, None] - a[:, :, None]                                                # (N, 2, M, 2)
    t = np.clip((diff * ab[:, :, None]).sum(-1) / ((ab * ab).sum(-1)[:, :, None] + 1e-9), 0, 1)
    d = np.linalg.norm(diff - t[..., None] * ab[:, :, None], axis=-1)                   # (N, 2, M)
    return d.min(1).mean(1)


def fit(cam, box, label, wheels_img, hscale=1.0):
    L, Wd, H = DIMS.get(label, DIMS["car"])
    c0 = cam.h; cam.h = c0 * hscale
    try:
        x1, y1, x2, y2 = box
        g0 = cam.to_ground(np.array([[(x1 + x2) / 2, y2]]))[0]
        if not np.all(np.isfinite(g0)):
            return None
        wg = cam.to_ground(wheels_img) if len(wheels_img) else np.zeros((0, 2))
        wg = wg[np.isfinite(wg).all(1)]
        best = None
        for span, step, pstep, pc in ((6.0, 0.4, 7.5, None), (0.8, 0.1, 1.5, "best")):
            if pc is None:
                psis = np.radians(np.arange(0, 180, pstep)); cu, cv = g0
            else:
                psis = best[2] + np.radians(np.arange(-6, 6.01, pstep)); cu, cv = best[0], best[1]
            us, vs = np.meshgrid(np.arange(-span, span + 1e-9, step) + cu, np.arange(-span, span + 1e-9, step) + cv)
            us, vs = us.ravel(), vs.ravel()
            for psi in psis:
                Pc = corners(us, vs, np.full_like(us, psi), L, Wd, H)
                B, ok = project_boxes(cam, Pc)
                sc = np.where(ok, iou_many(B, np.array(box)), -1)
                if len(wg):
                    sc = sc - LAMBDA * wheel_dist(Pc[:, :4, :2], wg)
                k = int(np.argmax(sc))
                if best is None or sc[k] > best[3]:
                    best = (us[k], vs[k], psi, float(sc[k]))
        u, v, psi, s = best
        P = corners(np.array([u]), np.array([v]), np.array([psi]), L, Wd, H)[0]
        B, _ = project_boxes(cam, P[None])
        return {"u": float(u), "v": float(v), "psi": float(psi), "score": s, "iou": float(iou_many(B, np.array(box))[0]),
                "foot_ground": P[:4, :2].tolist(), "foot_image": cam.to_image(P[:4]).tolist(), "corners_image": cam.to_image(P).tolist(),
                "n_wheels": int(len(wg)), "dims": [L, Wd, H]}
    finally:
        cam.h = c0


def poly_metrics(rec, poly, height):
    mk = np.zeros((720, 1280), np.uint8)
    cv2.fillPoly(mk, [np.round(np.array(poly)).astype(np.int32)], 1)
    ys, xs = np.nonzero(mk)
    if len(ys) < 5:
        return None
    return A.EP.foot_px(rec, ys, xs, height)                       # current zone setting (evaluate_policies)


def metric_metrics(cam, rec, foot):
    """share of the footprint area in the rail zone, and the gap (m) between them, on the road"""
    zf = (A.ROOT / "data" / "zones_v2" / f"{rec}.json") if A.EP.ZONES == "drawn" else (A.WORK / "zones" / f"{rec}.json")
    zpoly = cam.to_ground(np.float32(json.loads(zf.read_text())["rail" if A.EP.ZONES == "drawn" else "vertices"]))
    if not np.isfinite(zpoly).all():
        zpoly = zpoly[np.isfinite(zpoly).all(1)]
    allp = np.r_[zpoly, np.array(foot)]; lo = allp.min(0) - 1; S = 20.0                     # 5 cm raster
    shp = tuple(((allp.max(0) + 1 - lo) * S).astype(int)[::-1] + 1)
    if shp[0] * shp[1] > 4e7:
        return None
    zm = np.zeros(shp, np.uint8); fm = np.zeros(shp, np.uint8)
    cv2.fillPoly(zm, [np.round((zpoly - lo) * S).astype(np.int32)], 1)
    cv2.fillPoly(fm, [np.round((np.array(foot) - lo) * S).astype(np.int32)], 1)
    if fm.sum() == 0:
        return None
    share = float((zm[fm > 0] > 0).mean())
    dt = cv2.distanceTransform((1 - zm).astype(np.uint8), cv2.DIST_L2, 5) / S
    return share, float(dt[fm > 0].min())


def main() -> int:
    import csv as _csv
    cams = cameras()
    meta = json.loads((W.OUT / "stops.json").read_text()); dets = json.loads((W.OUT / "detections.json").read_text())
    recs, cl = W.stops()
    cmap = {F1.key(r, c): c for r in recs for c in cl[r]}
    if "--scale-check" in ARGS:
        L = ["Scale check: median IoU of car-sized boxes fitted to car stops (not cut off), camera height x factor", ""]
        for su in sorted(cams):
            st = [s for s in meta.values() if setup_of(s["recording"]) == su and cmap[s["key"]]["label"] == "car"
                  and s["box"][3] < 712 and s["box"][0] > 5 and s["box"][2] < 1275][:80]
            row = []
            for fct in (0.7, 0.85, 1.0, 1.15, 1.3, 1.5):
                v = [fit(cams[su], s["box"], "car", np.zeros((0, 2)), fct) for s in st]
                row.append((fct, float(np.median([x["iou"] for x in v if x]))))
            L.append(f"- {su} (h = {cams[su].h:.2f} m from the gauge, {len(st)} car stops): " +
                     ", ".join(f"x{f}: {i:.3f}" for f, i in row))
            print(L[-1], flush=True)
        (GEO / "scale_check.md").write_text("\n".join(L) + "\n")
        return 0
    if "--score-only" in ARGS:                 # re-score saved boxes under the current zone setting
        out = json.loads((GEO / "box3d.json").read_text())
        for k, b in out.items():
            r = k.split("|")[0]; st = next(v for v in meta.values() if v["key"] == k)
            b["image_rule"] = poly_metrics(r, b["foot_image"], st["box"][3] - st["box"][1])
            b["metric"] = metric_metrics(cams[setup_of(r)], r, b["foot_ground"])
        score(out, recs, cl)
        return 0
    out = {}
    for i, (sid, st) in enumerate(meta.items()):
        r = st["recording"]; c = cmap[st["key"]]
        cam = cams[setup_of(r)]
        res = fit(cam, st["box"], c["label"], wheel_points(st, dets))
        if res is None:
            continue
        res["image_rule"] = poly_metrics(r, res["foot_image"], st["box"][3] - st["box"][1])
        res["metric"] = metric_metrics(cam, r, res["foot_ground"])
        out[st["key"]] = res
        if (i + 1) % 200 == 0:
            print(i + 1, "of", len(meta), flush=True)
    (GEO / "box3d.json").write_text(json.dumps(out))
    score(out, recs, cl)
    return 0


def score(out, recs, cl):
    segs = []
    for s in csv.DictReader(open(A.DS / "annotations" / "segments.csv")):
        sub = s["sublabel"]
        cls = "on" if sub in A.ON else "close" if sub in A.CLOSE_SUB else "safe" if sub in A.SAFE else None
        segs.append({"recording": s["recording"], "site": s["site"], "cls": cls, "start": float(s["event_start_s"]), "end": float(s["event_end_s"])})
    site_recs = {s: [r for r in recs if r.startswith(s)] for s in ("10th", "bicentennial")}
    hrs = {s: F1.HOURS * len(v) / len(recs) for s, v in site_recs.items()}

    def kind_box(r, c):
        return F1.decide(*F1.foot_metrics(r, c["box"], 0, 0.25))

    def kind_img(r, c):
        b = out.get(F1.key(r, c))
        return F1.decide(*b["image_rule"]) if b and b["image_rule"] else kind_box(r, c)

    def kind_metric(D):
        def f(r, c):
            b = out.get(F1.key(r, c))
            if not b or not b["metric"]:
                return kind_box(r, c)
            share, gap = b["metric"]
            return "on" if share >= 0.05 else ("close" if gap <= D else None)
        return f

    def union(f):
        def g(r, c):
            ks = {f(r, c), kind_box(r, c)} - {None}
            return "on" if "on" in ks else ("close" if ks else None)
        return g
    variants = [("box (E8)", kind_box), ("3D box, image rule", kind_img)] + \
               [(f"3D box, metric rule, too close <= {D} m", kind_metric(D)) for D in DS_] + \
               [("3D box image rule, or box", union(kind_img))] + [(f"3D box metric <= {D} m, or box", union(kind_metric(D))) for D in DS_]
    res = {}
    for name, fn in variants:
        ev = {r: [(c["start"] + A.STAT, c["last"], k) for c in cl[r] if c["dur"] >= A.STAT for k in [fn(r, c)] if k] for r in recs}
        for pol in ("on", "merged"):
            al = {r: A.merge([(a, b) for a, b, k in ev[r] if pol == "merged" or k == "on"]) for r in recs}
            res[(name, pol, "all")] = F1.score(al, segs, recs, pol, F1.HOURS)
            for s, rr in site_recs.items():
                res[(name, pol, s)] = F1.score(al, segs, rr, pol, hrs[s])
    ious = [v["iou"] for v in out.values()]
    L = ["# E36: 3D boxes from the camera geometry, footprint = the box's bottom face", "",
         f"{len(out)} stops fitted; median IoU of the projected box with the YOLO box {np.median(ious):.2f}; "
         f"{np.mean([v['n_wheels'] > 0 for v in out.values()]):.0%} with wheels used. Scored exactly as E8 / E16 (v4 labels, 3.8 h).", ""]
    for pol, title in (("on", "On-track policy (alarm only on the tracks)"), ("merged", "Merged policy (on the tracks or too close)")):
        L += [f"## {title}", "", "| Footprint | Recall | False/h | Precision | F1 | 10th: recall / false/h | bicentennial: recall / false/h |",
              "|---|---|---|---|---|---|---|"]
        for name, _ in variants:
            a = res[(name, pol, "all")]; t_ = res[(name, pol, "10th")]; b = res[(name, pol, "bicentennial")]
            L.append(f"| {name} | {a['recall']:.2f} ({a['caught']}/{a['n']}) | {a['false_h']:.1f} | {a['precision']:.2f} | {a['F1']:.2f} | "
                     f"{t_['recall']:.2f} / {t_['false_h']:.1f} | {b['recall']:.2f} / {b['false_h']:.1f} |")
        L.append("")
    text = "\n".join(L)
    p = HERE / f"fix5_results{os.environ.get('RCS_OUT_TAG', '')}.md"
    old = p.read_text() if p.exists() else ""
    notes = "\n## What it shows" + old.split("\n## What it shows", 1)[1] if "\n## What it shows" in old else ""
    p.write_text(text + "\n" + notes)
    print(text)


if __name__ == "__main__":
    raise SystemExit(main())
