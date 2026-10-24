"""E36 step 2: a full camera calibration per setup from the crossing itself (no site measurements).

  rails + joints  two directions on the road at right angles: the rails, and the joints between the concrete crossing
                  panels (short segments inside the rail zone that do not point at the rail vanishing point). Their two
                  vanishing points give the horizon and the focal length, f^2 = -(v_rail - p).(v_joint - p), and the
                  world vertical n ~ K^T (v_rail x v_joint). Median over the empty-crossing pictures of the setup.
                  (Poles and building edges, vanishing.py, were unreliable: almost parallel at two setups and wrong at
                  bicentennial. They agree at 10th: 1035 px against 1039-1077 from the joints.)
  scale         the two rails of a track are 1.435 m apart (inner edges; ~1.5 m between the rail centres): rail-direction
                segments mapped to the ground, their across-rail positions clustered; the camera height follows
Ground frame: u along the rails, v across them (metres), camera above (0, 0) at height h; principal point = image centre.

    .venv-vjepa/bin/python experiments/railwayvids/geometry/calibrate.py
Writes data/geometry/calibration.json and data/geometry/bev_<setup>.jpg (top-down views with a 1 m grid)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.argv = [sys.argv[0]]
sys.path.insert(0, str(HERE))
import vanishing as VP  # noqa: E402

OUT = ROOT / "data" / "geometry"
P = np.array([640.0, 360.0])
SAME_POSE = {}
GAUGE_CENTRES = 1.50          # m between rail centres (1.435 m gauge + rail head)


class Cam:
    def __init__(self, f, n, r, h=1.0):
        self.f, self.h = f, h
        self.K = np.array([[f, 0, P[0]], [0, f, P[1]], [0, 0, 1.0]]); self.Ki = np.linalg.inv(self.K)
        self.n = n / np.linalg.norm(n); r = r - (r @ self.n) * self.n; self.r = r / np.linalg.norm(r)
        self.s = np.cross(self.n, self.r)

    def to_ground(self, pts):
        """image points (N, 2) -> ground (N, 2) [u along rails, v across], metres; NaN above the horizon"""
        d = (self.Ki @ np.c_[pts, np.ones(len(pts))].T).T
        den = d @ self.n
        X = self.h * d / np.where(den > 1e-9, den, np.nan)[:, None]
        return np.c_[X @ self.r, X @ self.s]

    def to_image(self, uvz):
        """ground points with height (N, 3) [u, v, z above the road] -> image (N, 2)"""
        uvz = np.atleast_2d(uvz)
        X = self.h * self.n + uvz[:, :1] * self.r + uvz[:, 1:2] * self.s - uvz[:, 2:3] * self.n
        x = (self.K @ X.T).T
        return x[:, :2] / x[:, 2:3]

    def json(self):
        return {"f": self.f, "h": self.h, "n": self.n.tolist(), "r": self.r.tolist()}

    @staticmethod
    def load(d):
        return Cam(d["f"], np.array(d["n"]), np.array(d["r"]), d["h"])


def vertical_dir(f, v_rail, segs):
    """unit world-vertical (camera coords, pointing down) at right angles to the rails, best fitting the segments"""
    K = np.array([[f, 0, P[0]], [0, f, P[1]], [0, 0, 1.0]]); Ki = np.linalg.inv(K)
    r = Ki @ [*v_rail, 1]; r /= np.linalg.norm(r)
    a = np.cross(r, [1.0, 0, 0]); a /= np.linalg.norm(a); b = np.cross(r, a)
    lines, mids, dirs, ln = VP.seg_arrays(segs)
    best = None
    for phi in np.radians(np.arange(0, 360, 0.1)):
        n = np.cos(phi) * a + np.sin(phi) * b
        if n[1] <= 0.2:                                   # must point down in the image (camera looks down)
            continue
        v = K @ n
        d = (v[:2][None] - mids * v[2]); d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
        ang = np.degrees(np.arccos(np.clip(np.abs((d * dirs).sum(1)), 0, 1)))
        cost = (ln * np.minimum(ang, 3.0)).sum()          # truncated: outliers count at most 3 degrees
        if best is None or cost < best[0]:
            best = (cost, n, float(np.median(ang)))
    return best[1], best[2]


def rail_joint_vps(rec):
    img = cv2.imread(str(VP.REFS / f"{rec}.png"))
    vr, _ = VP.rail_vp(img, rec)
    s = VP.segments(img); lines, mids, dirs, ln = VP.seg_arrays(s)
    z = json.loads((VP.Z2 / f"{rec}.json").read_text()); m = np.zeros((720, 1280), np.uint8)
    cv2.fillPoly(m, [np.round(np.float32(z["rail"])).astype(np.int32)], 1)
    inz = m[np.clip(mids[:, 1].astype(int), 0, 719), np.clip(mids[:, 0].astype(int), 0, 1279)] > 0
    tr = vr - mids; tr /= np.linalg.norm(tr, axis=1, keepdims=True)
    across = np.degrees(np.arccos(np.clip(np.abs((tr * dirs).sum(1)), 0, 1))) > 25
    keep = inz & across & (ln >= 12)
    acc = lambda v: -float((vr - P) @ (v - P)) > 300 ** 2
    vj, inl = VP.ransac_vp(lines[keep], mids[keep], dirs[keep], ln[keep], tol_deg=3.0, iters=6000, accept=acc)
    return vr, vj, int(inl.sum())


def camera_from(vr, vj):
    f = float(np.sqrt(-(vr - P) @ (vj - P)))
    K = np.array([[f, 0, P[0]], [0, f, P[1]], [0, 0, 1.0]])
    hz = np.cross([*vr, 1.0], [*vj, 1.0])
    n = K.T @ hz; n /= np.linalg.norm(n)
    if n[1] < 0:
        n = -n
    return Cam(f, n, np.linalg.inv(K) @ [*vr, 1.0])


def gauge_units(cam, img, rail_poly):
    m = np.zeros((720, 1280), np.uint8); cv2.fillPoly(m, [np.round(np.float32(rail_poly)).astype(np.int32)], 1)
    seg = VP.segments(img)
    v = []
    for x1, y1, x2, y2 in seg:
        mx, my = int(min(719, (y1 + y2) / 2)), int(min(1279, (x1 + x2) / 2))
        if not m[mx, my]:
            continue
        g = cam.to_ground(np.array([[x1, y1], [x2, y2]]))
        d = g[1] - g[0]; L = np.linalg.norm(d)
        if not np.isfinite(L) or L < 0.3 or abs(d[0]) / L < 0.995:
            continue
        v.append(((g[0, 1] + g[1, 1]) / 2, L))
    v = np.array(v)
    # 1-D clusters of across-rail positions (rail edges of one rail lie within a few cm)
    order = np.argsort(v[:, 0]); x, w = v[order, 0], v[order, 1]
    cl = [[x[0], w[0], x[0] * w[0]]]
    for xi, wi in zip(x[1:], w[1:]):
        if xi - cl[-1][0] < 0.03:
            cl[-1][1] += wi; cl[-1][2] += xi * wi; cl[-1][0] = xi
        else:
            cl.append([xi, wi, xi * wi])
    cen = sorted([(c[2] / c[1], c[1]) for c in cl if c[1] > 0.05 * max(c[1] for c in cl)])
    # the crossings have outer panel | rail | gauge panel | rail | outer panel: the rails bound the widest gap between
    # neighbouring lines (the gauge panel has no lines along the rails)
    strong = sorted(cen, key=lambda c: -c[1])[:6]
    xs = sorted(c[0] for c in strong)
    gaps = np.diff(xs)
    k = int(np.argmax(gaps))
    return xs, gaps, (xs[k], xs[k + 1])


def main() -> int:
    V = json.loads((OUT / "vanishing.json").read_text())
    res = {}
    for su in sorted(V, key=lambda k: k in SAME_POSE):
        v = V[su]
        if su in SAME_POSE:
            res[su] = dict(res[SAME_POSE[su]], same_pose_as=SAME_POSE[su])
            print(su, "= calibration of", SAME_POSE[su]); continue
        per = [rail_joint_vps(r) for r in v["recordings"]]
        per = [x for x in per if x[1] is not None and -float((x[0] - P) @ (x[1] - P)) > 0]
        vr = np.median([x[0] for x in per], 0); vj = np.median([x[1] for x in per], 0)
        cam = camera_from(vr, vj); f = cam.f
        rec = v["recordings"][0]; img = cv2.imread(str(VP.REFS / f"{rec}.png"))
        s = VP.segments(img); lines, mids, dirs, ln = VP.seg_arrays(s)
        vert = s[(np.abs(dirs[:, 1]) > np.cos(np.radians(15))) & (ln >= 25)]
        v3 = cam.K @ cam.n                                     # check: how well the poles point at the implied vertical
        d = v3[:2][None] - mids[(np.abs(dirs[:, 1]) > np.cos(np.radians(15))) & (ln >= 25)] * v3[2]
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        dv = dirs[(np.abs(dirs[:, 1]) > np.cos(np.radians(15))) & (ln >= 25)]
        med_ang = float(np.median(np.degrees(np.arccos(np.clip(np.abs((d * dv).sum(1)), 0, 1)))))
        z = json.loads((VP.Z2 / f"{rec}.json").read_text())
        xs, gaps, rails = gauge_units(cam, img, z["rail"])
        cam.h = GAUGE_CENTRES / (rails[1] - rails[0])            # camera height in metres
        res[su] = {"camera": cam.json(), "camera_gauge": cam.json(), "rail_vp": vr.tolist(), "joint_vp": vj.tolist(),
                   "focal_per_recording": [round(float(np.sqrt(-(x[0] - P) @ (x[1] - P)))) for x in per],
                   "vertical_median_error_deg": med_ang, "rails_v_m": [x * cam.h for x in rails],
                   "line_positions_units": [round(x, 3) for x in xs], "gaps_units": [round(g, 3) for g in gaps]}
        print(su, f"f={f:.0f}", f"vertical fit median {med_ang:.2f} deg", "gaps", [f"{g:.3f}" for g in gaps],
              f"-> camera height {cam.h:.2f} m", flush=True)
    (OUT / "calibration.json").write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
