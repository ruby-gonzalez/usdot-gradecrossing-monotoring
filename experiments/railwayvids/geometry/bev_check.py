"""E36 visual check: warp the empty crossing of a setup to a top-down view with the vanishing.py calibration.

    .venv-vjepa/bin/python experiments/railwayvids/geometry/bev_check.py <setup> [focal or 0] [out.jpg]
"""
import json, cv2, numpy as np, sys
V = json.load(open("data/geometry/vanishing.json"))
P = np.array([640., 360.])
def bev(su, f=None, out="bev.jpg"):
    v = V[su]; rec = v["recordings"][0]
    f = f or v["focal_from_rail"]
    K = np.array([[f, 0, P[0]], [0, f, P[1]], [0, 0, 1]]); Ki = np.linalg.inv(K)
    n = Ki @ [*v["vertical"], 1]; n /= np.linalg.norm(n)            # world vertical in camera coords
    if n[1] < 0: n = -n                                              # pointing down (image y grows downward)
    r = Ki @ [*v["rail"], 1]; r -= (r @ n) * n; r /= np.linalg.norm(r)
    s = np.cross(n, r)
    # ground plane: n . X = 1 (camera height = 1 unit). image -> ground coords (a along rails, b across)
    def to_ground(pts):
        d = (Ki @ np.c_[pts, np.ones(len(pts))].T).T
        X = d / (d @ n)[:, None]
        return np.c_[X @ r, X @ s]
    img = cv2.imread(f"data/railwayvids_work/refs/{rec}.png")
    ys, xs = np.mgrid[300:720:2, 0:1280:2]
    g = to_ground(np.c_[xs.ravel(), ys.ravel()])
    # homography image->ground from 4 points, then warp
    src = np.float32([[200, 700], [1100, 700], [1000, 420], [300, 420]]); dst = to_ground(src)
    H = cv2.getPerspectiveTransform(src, np.float32(dst))
    lo, hi = np.percentile(g, 1, 0), np.percentile(g, 99, 0)
    S = 900 / max(hi - lo)
    T = np.array([[S, 0, -lo[0] * S], [0, S, -lo[1] * S], [0, 0, 1]])
    W = cv2.warpPerspective(img, T @ H, (int((hi - lo)[0] * S), int((hi - lo)[1] * S)))
    z = json.load(open(f"data/zones_v2/{rec}.json"))
    rail = to_ground(np.float32(z["rail"]))
    cv2.polylines(W, [np.round((rail - lo) * S).astype(np.int32)], True, (0, 0, 255), 2)
    cv2.imwrite(out, W)
    return to_ground
bev(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else None, sys.argv[3] if len(sys.argv) > 3 else "/tmp/x.jpg")
