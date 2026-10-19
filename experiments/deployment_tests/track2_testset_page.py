"""Tier 2 #11b: a fresh Track 2 test set, labelled by hand, that no model helped to make.

15 random seconds per recording (seed 23), none of them hand-labelled or reviewed before and at least 3 s apart.
Same labelling page as the first 600 seconds (occupied / clear / unsure; zones shown), answers not shown anywhere.
After labelling (saved as data/occupancy_test_labels.json) every Track 2 detector, including the segmentation models
that made the automatic truth, can be scored fairly on these seconds.

    .venv-vjepa/bin/python experiments/deployment_tests/track2_testset_page.py
Writes data/occupancy_gt/test.html, test_items.json, test_frames/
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
from make_gt_page import PAGE, H, W  # noqa: E402

GT = ROOT / "data" / "occupancy_gt"
PER_REC = 15


def main() -> int:
    used = set()
    for f in ("occupancy_labels.json", "occupancy_review_labels.json"):
        used |= {x["id"] for x in json.load(open(ROOT / "data" / f))["labels"]}
    truth = json.loads((GT / "truth_v1.json").read_text())
    light = {r["recording"]: r["lighting"] for r in csv.DictReader(open(ROOT / "data" / "railway_crossing_stops_v4" / "annotations" / "recordings.csv"))}
    rng = np.random.default_rng(23)
    items = []
    for rec in sorted(truth):
        ts = [int(t) for t in truth[rec]["t"] if f"{rec}_{int(t)}" not in used and t >= 5]
        rng.shuffle(ts); pick = []
        for t in ts:
            if all(abs(t - p) >= 3 for p in pick):
                pick.append(t)
            if len(pick) == PER_REC:
                break
        items += [{"recording": rec, "t": float(t), "lighting": light[rec]} for t in sorted(pick)]
    (GT / "test_frames").mkdir(exist_ok=True)
    caps = {}
    for x in items:
        rec = x["recording"]; site, name = rec.split("_", 1)
        if rec not in caps:
            caps[rec] = cv2.VideoCapture(str(ROOT / "data" / "railwayvids" / site / "unclipped" / f"{name}.MP4"))
        cap = caps[rec]; fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(x["t"] * fps))); ok, f = cap.read()
        f = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)
        z = json.loads((ROOT / "data" / "zones_v2" / f"{rec}.json").read_text()); sc = W / 1280
        polys = [(np.round(np.float32(z["rail"]) * sc).astype(np.int32), (40, 40, 230))] + \
                [(np.round(np.float32(q) * sc).astype(np.int32), c) for q, c in zip(z["approach"], [(0, 150, 255), (40, 190, 40), (255, 130, 0)])]
        iid = f"{rec}_{x['t']:.0f}"
        cv2.imwrite(str(GT / "test_frames" / f"{iid}_raw.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 85])
        over = f.copy()
        for q, c in polys:
            cv2.fillPoly(over, [q], c)
        g = cv2.addWeighted(over, 0.18, f, 0.82, 0)
        for q, c in polys:
            cv2.polylines(g, [q], True, c, 2, cv2.LINE_AA)
        cv2.imwrite(str(GT / "test_frames" / f"{iid}.jpg"), g, [cv2.IMWRITE_JPEG_QUALITY, 85])
        x.update({"id": iid, "img": f"test_frames/{iid}.jpg", "raw": f"test_frames/{iid}_raw.jpg", "window": rec})
    (GT / "test_items.json").write_text(json.dumps(items, indent=1))
    page = PAGE.replace("__ITEMS__", json.dumps(items)).replace('"occupancy-gt-v1"', '"occupancy-test-v1"')
    page = page.replace("occupancy_labels.json", "occupancy_test_labels.json").replace("(window ${x.window})", "")
    (GT / "test.html").write_text(page)
    from collections import Counter
    print(f"{len(items)} seconds -> {GT / 'test.html'}; by lighting {dict(Counter(x['lighting'] for x in items))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
