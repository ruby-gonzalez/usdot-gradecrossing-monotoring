"""E36 step 1: vanishing points of each camera setup, found automatically (no site measurements).

  rail      the rails: line segments (OpenCV LSD) on the empty-crossing picture, inside the drawn rail zone and roughly
            along it; RANSAC intersection
  road      the traffic direction: bottom-centre paths of YOLO vehicle tracks (E8 detections, 5 fps, IoU tracker) that
            cross the rail zone and move >= 100 px; one straight line per track; RANSAC intersection
  vertical  near-vertical segments (poles, masts, building edges) on the empty-crossing picture; RANSAC intersection
Checks (square pixels, principal point = image centre): rails and the vertical are at right angles in the world, and so
are the road and the vertical, so each pair gives a focal length f^2 = -(v1 - p).(v3 - p); the two should agree.
The horizon is the line through the rail and road vanishing points.

    .venv-vjepa/bin/python experiments/railwayvids/geometry/vanishing.py
Writes data/geometry/vanishing.json and data/geometry/vp_<setup>.jpg
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.argv = [sys.argv[0]]
sys.path.insert(0, str(HERE))
import error_audit as A  # noqa: E402

OUT = ROOT / "data" / "geometry"
REFS = ROOT / "data" / "railwayvids_work" / "refs"
Z2 = ROOT / "data" / "zones_v2"
P = np.array([640.0, 360.0])
RNG = np.random.default_rng(0)
VEH = {"car", "truck", "bus", "motorcycle"}


def hline(p, q):
    return np.cross([p[0], p[1], 1.0], [q[0], q[1], 1.0])


def ransac_vp(lines, mids, dirs, weights, tol_deg=2.0, iters=4000, accept=None):
    """lines (N,3) homogeneous, mids (N,2), dirs (N,2) unit: VP that most segments point at (angle < tol).
    accept(v): optional constraint on a candidate (e.g. the vertical VP must lie below the image)."""
    best, best_in = None, None
    n = len(lines)
    if n < 2:
        return None, np.zeros(n, bool)
    for _ in range(iters):
        i, j = RNG.choice(n, 2, replace=False)
        v = np.cross(lines[i], lines[j])
        if abs(v[2]) < 1e-9:
            continue
        v = v[:2] / v[2]
        if accept is not None and not accept(v):
            continue
        d = v - mids; d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
        ang = np.degrees(np.arccos(np.clip(np.abs((d * dirs).sum(1)), 0, 1)))
        inl = ang < tol_deg
        if best_in is None or weights[inl].sum() > weights[best_in].sum():
            best, best_in = v, inl
    if best_in is None:                                   # no candidate passed accept()
        return None, np.zeros(n, bool)
    # least squares on inliers: minimise sum w * (l . [v, 1])^2 with normalised lines
    L = lines[best_in] / np.linalg.norm(lines[best_in][:, :2], axis=1, keepdims=True)
    w = np.sqrt(weights[best_in])[:, None]
    sol, *_ = np.linalg.lstsq(L[:, :2] * w, -L[:, 2:3] * w, rcond=None)
    sol = sol.ravel()
    if accept is not None and not accept(sol):           # near-parallel lines: the refit can jump; keep the RANSAC point
        sol = best
    return sol, best_in


def segments(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    s = lsd.detect(g)[0]
    return np.zeros((0, 4)) if s is None else s.reshape(-1, 4)


def seg_arrays(s):
    p, q = s[:, :2], s[:, 2:]
    d = q - p; ln = np.linalg.norm(d, axis=1); d = d / (ln[:, None] + 1e-9)
    lines = np.array([hline(a, b) for a, b in zip(p, q)])
    return lines, (p + q) / 2, d, ln


def rail_vp(img, rec):
    z = json.loads((Z2 / f"{rec}.json").read_text())
    poly = np.float32(z["rail"])
    m = np.zeros((720, 1280), np.uint8); cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 1)
    m = cv2.dilate(m, np.ones((15, 15), np.uint8))
    ys, xs = np.nonzero(m); c = np.cov(np.vstack([xs, ys]))
    axis = np.linalg.eigh(c)[1][:, -1]                            # long axis of the drawn zone
    s = segments(img)
    lines, mids, dirs, ln = seg_arrays(s)
    inside = m[np.clip(mids[:, 1].astype(int), 0, 719), np.clip(mids[:, 0].astype(int), 0, 1279)] > 0
    along = np.abs(dirs @ axis) > np.cos(np.radians(20))
    keep = inside & along & (ln >= 30)
    v, inl = ransac_vp(lines[keep], mids[keep], dirs[keep], ln[keep])
    return v, s[keep][inl]


def vertical_vp(img):
    s = segments(img)
    lines, mids, dirs, ln = seg_arrays(s)
    keep = (np.abs(dirs[:, 1]) > np.cos(np.radians(15))) & (ln >= 25)
    # the cameras look down, so vertical lines meet below the image
    v, inl = ransac_vp(lines[keep], mids[keep], dirs[keep], ln[keep], tol_deg=1.5, accept=lambda v: v[1] > 1500)
    return v, s[keep][inl]


def tracks(rec):
    fr = json.loads((A.WORK / "yolo_full" / f"{rec}.json").read_text())["frames"]
    active, done = [], []
    for f in fr:
        boxes = [np.array(b[:4], float) for b in f["boxes"] if b[4] in VEH and b[5] >= 0.4]
        used = set(); still = []
        for tr in active:
            if f["t"] - tr["t"][-1] > 0.5:
                done.append(tr); continue
            best, bi = 0.3, None
            for k, b in enumerate(boxes):
                if k not in used:
                    v = A.iou(tr["b"][-1], b)
                    if v > best:
                        best, bi = v, k
            if bi is not None:
                used.add(bi); tr["b"].append(boxes[bi]); tr["t"].append(f["t"])
            still.append(tr)
        active = still + [{"b": [b], "t": [f["t"]]} for k, b in enumerate(boxes) if k not in used]
    return done + active


def road_vp(recs):
    rail = {}
    lines, mids, dirs, w, paths = [], [], [], [], []
    for rec in recs:
        z = json.loads((Z2 / f"{rec}.json").read_text())
        m = np.zeros((720, 1280), np.uint8); cv2.fillPoly(m, [np.round(np.float32(z["rail"])).astype(np.int32)], 1)
        for tr in tracks(rec):
            if len(tr["b"]) < 8:
                continue
            b = np.array(tr["b"]); pts = np.c_[(b[:, 0] + b[:, 2]) / 2, b[:, 3]]
            pts = pts[(b[:, 3] < 712) & (b[:, 0] > 3) & (b[:, 2] < 1277)]     # not cut off by the image edge
            if len(pts) < 6 or np.linalg.norm(pts[-1] - pts[0]) < 100:
                continue
            if not any(m[int(min(719, y)), int(min(1279, x))] for x, y in pts):
                continue                                                      # must cross the rail zone
            c = pts.mean(0); u, sv, vt = np.linalg.svd(pts - c)
            if sv[1] / (sv[0] + 1e-9) > 0.08:                               # not a straight path (turning)
                continue
            d = vt[0]
            lines.append(hline(c, c + d)); mids.append(c); dirs.append(d); w.append(np.linalg.norm(pts[-1] - pts[0])); paths.append(pts)
    if len(lines) < 2:
        return None, []
    v, inl = ransac_vp(np.array(lines), np.array(mids), np.array(dirs), np.array(w), tol_deg=3.0)
    return v, [p for p, k in zip(paths, inl) if k]


def focal(v1, v3):
    f2 = -float((v1 - P) @ (v3 - P))
    return np.sqrt(f2) if f2 > 0 else float("nan")


def draw(img, vp, segs, color):
    for x1, y1, x2, y2 in segs:
        cv2.line(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        if vp is not None and np.all(np.abs(vp) < 2e4):
            m = ((x1 + x2) / 2, (y1 + y2) / 2)
            cv2.line(img, (int(m[0]), int(m[1])), (int(vp[0]), int(vp[1])), color, 1, cv2.LINE_AA)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    setups = defaultdict(list)
    for f in sorted((A.WORK / "zones").glob("*.json")):
        setups[json.loads(f.read_text())["setup"]].append(f.stem)
    res = {}
    for su, recs in setups.items():
        ref = cv2.imread(str(REFS / f"{recs[0]}.png"))
        vr, sr = rail_vp(ref, recs[0])
        vv, sv = vertical_vp(ref)
        vd, paths = road_vp(recs)
        fr, fd = (focal(vr, vv) if vr is not None and vv is not None else float("nan"),
                  focal(vd, vv) if vd is not None and vv is not None else float("nan"))
        ang = float("nan")
        if vr is not None and vd is not None and np.isfinite(fr):
            f = np.nanmean([fr, fd]); K = np.array([[f, 0, P[0]], [0, f, P[1]], [0, 0, 1]])
            a = np.linalg.solve(K, [*vr, 1]); b = np.linalg.solve(K, [*vd, 1])
            ang = float(np.degrees(np.arccos(abs(a @ b) / np.linalg.norm(a) / np.linalg.norm(b))))
        res[su] = {"recordings": recs, "rail": None if vr is None else vr.tolist(), "road": None if vd is None else vd.tolist(),
                   "vertical": None if vv is None else vv.tolist(), "n_rail_segments": len(sr), "n_vertical_segments": len(sv),
                   "n_road_tracks": len(paths), "focal_from_rail": fr, "focal_from_road": fd, "rail_road_angle_deg": ang}
        img = ref.copy()
        draw(img, vr, sr, (0, 0, 255)); draw(img, vv, sv, (255, 128, 0))
        for p in paths[:60]:
            cv2.polylines(img, [np.round(p).astype(np.int32)], False, (0, 255, 0), 2)
            if vd is not None and np.all(np.abs(vd) < 2e4):
                cv2.line(img, tuple(np.round(p[-1]).astype(int)), (int(vd[0]), int(vd[1])), (0, 255, 0), 1, cv2.LINE_AA)
        if vr is not None and vd is not None:
            h = hline(vr, vd); x0, x1 = -2000, 3280
            if abs(h[1]) > 1e-9:
                cv2.line(img, (x0, int(-(h[0] * x0 + h[2]) / h[1])), (x1, int(-(h[0] * x1 + h[2]) / h[1])), (0, 255, 255), 2)
        cv2.putText(img, f"{su}: f(rail)={fr:.0f} f(road)={fd:.0f} rail-road angle={ang:.0f} deg", (10, 30), 0, 0.8, (0, 255, 255), 2)
        cv2.imwrite(str(OUT / f"vp_{su}.jpg"), img)
        print(su, json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in res[su].items() if k != "recordings"}), flush=True)
    (OUT / "vanishing.json").write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
