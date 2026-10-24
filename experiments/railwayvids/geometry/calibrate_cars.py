"""E36 step 2b: the camera height of each setup from the cars themselves (no site measurement).

The focal length and the camera's orientation stay those from the rails and panel joints (calibrate.py). Searching the
focal length here as well does not work: matching 2D boxes always preferred the longest focal length tried (1750 px),
because focal length and height trade off. For a grid of camera heights, fit car-sized boxes (4.6 x 1.85 x 1.5 m) to up to 60 car stops of the setup that are not cut
off by the image edge, and keep the height with the highest median IoU between the projected box and the YOLO box.
The rail-gauge height of calibrate.py is kept for comparison.

    .venv-vjepa/bin/python experiments/railwayvids/geometry/calibrate_cars.py
Updates data/geometry/calibration.json (camera = the refined one; camera_gauge = calibrate.py's) and writes
data/geometry/calibration_cars.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.argv = [sys.argv[0]]
sys.path.insert(0, str(HERE))
import calibrate as CB  # noqa: E402
import fix5_box3d as B3  # noqa: E402
import vanishing as VP  # noqa: E402

HEIGHTS = np.arange(0.8, 5.01, 0.1)


def main() -> int:
    C = json.loads((B3.GEO / "calibration.json").read_text()); V = json.loads((B3.GEO / "vanishing.json").read_text())
    meta = json.loads((B3.W.OUT / "stops.json").read_text())
    recs, cl = B3.W.stops(); cmap = {B3.F1.key(r, c): c for r in recs for c in cl[r]}
    L = ["# Camera refined with car sizes (median IoU of car-sized boxes vs YOLO boxes)", ""]
    for su in sorted(C, key=lambda k: k in CB.SAME_POSE):
        if su in CB.SAME_POSE:
            C[su] = dict(C[CB.SAME_POSE[su]], same_pose_as=CB.SAME_POSE[su]); continue
        st = [s for s in meta.values() if B3.setup_of(s["recording"]) == su and cmap[s["key"]]["label"] == "car"
              and s["box"][3] < 712 and s["box"][0] > 5 and s["box"][2] < 1275][:60]
        base = C[su]["camera_gauge"]
        grid = []
        for f in (base["f"],):
            for h in HEIGHTS:
                cam = CB.Cam.load(dict(base, h=float(h)))
                v = [B3.fit(cam, s["box"], "car", np.zeros((0, 2))) for s in st]
                grid.append((float(np.median([x["iou"] for x in v if x])), f, float(h), cam))
            print(su, f, "best so far", max(grid, key=lambda g: g[0])[:3], flush=True)
        best = max(grid, key=lambda g: g[0])
        C[su]["camera_gauge"] = C[su].get("camera_gauge", C[su]["camera"])
        C[su]["car_fit_curve"] = [(round(g[2], 1), round(g[0], 3)) for g in grid]
        C[su]["camera"] = best[3].json(); C[su]["car_fit_median_iou"] = best[0]
        top = sorted(grid, key=lambda g: -g[0])[:5]
        L.append(f"- **{su}** ({len(st)} car stops): f = {best[1]} px, camera height {best[2]:.1f} m, median IoU {best[0]:.3f} "
                 f"(rail gauge gave {C[su]['camera_gauge']['h']:.2f} m at f = {C[su]['camera_gauge']['f']:.0f}). "
                 "Next best: " + "; ".join(f"f {g[1]}, h {g[2]:.1f}: {g[0]:.3f}" for g in top[1:]))
    (B3.GEO / "calibration.json").write_text(json.dumps(C, indent=1))
    (B3.GEO / "calibration_cars.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
