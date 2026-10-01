"""Danger zones: hand-drawn on one background per camera setup, transferred to every
recording of that setup by an ORB + RANSAC similarity transform between backgrounds."""
import cv2, glob, json, numpy as np
from pathlib import Path
REF = Path("data/railwayvids_work/refs"); OUT = Path("data/railwayvids_work/zones")
ANCHORS = {   # setup -> (anchor recording, polygon in 1280x720 source pixels, members)
  "10th_day":   ("10th_DSCF0315", [[0, 585], [700, 278], [850, 278], [240, 720], [0, 720]],
                 ["0311", "0315", "0320", "0344", "0348", "0373", "0375", "0390"]),
  "10th_night": ("10th_DSCF0302", [[0, 600], [720, 275], [850, 275], [380, 720], [0, 720]],
                 ["0270", "0302", "0304"]),
  "bic_day":    ("bicentennial_DSCF0009", [[0, 238], [1280, 525], [1280, 625], [0, 300]],
                 ["0009", "0015", "0017", "0022", "0053", "0350", "0383", "0384", "0385"]),
  "bic_night":  ("bicentennial_DSCF0066", [[0, 238], [1280, 525], [1280, 625], [0, 300]],
                 ["0064", "0066", "0069"]),
}
orb = cv2.ORB_create(3000)
def gray(rec):
    g = cv2.cvtColor(cv2.imread(str(REF / f"{rec}.png")), cv2.COLOR_BGR2GRAY)
    g[:60] = 0                                   # timestamp overlay
    return g
report = {}
for setup, (anchor, poly, members) in ANCHORS.items():
    site = anchor.split("_")[0]
    ka, da = orb.detectAndCompute(gray(anchor), None)
    for m in members:
        rec = f"{site}_DSCF{m}"
        M = np.array([[1, 0, 0], [0, 1, 0]], np.float64); inl = -1
        if rec != anchor:
            kb, db = orb.detectAndCompute(gray(rec), None)
            matches = sorted(cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db), key=lambda x: x.distance)[:600]
            src = np.float32([ka[x.queryIdx].pt for x in matches]); dst = np.float32([kb[x.trainIdx].pt for x in matches])
            est, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0)
            if est is not None and mask.sum() >= 30:
                M, inl = est, int(mask.sum())
        p = cv2.transform(np.float32(poly)[:, None, :], M).reshape(-1, 2)
        json.dump({"vertices": p.round(1).tolist(), "setup": setup, "anchor": anchor, "inliers": inl},
                  open(OUT / f"{rec}.json", "w"), indent=1)
        report[rec] = (setup, inl, round(float(M[0, 2]), 1), round(float(M[1, 2]), 1))
for k, v in report.items(): print(k, v)
