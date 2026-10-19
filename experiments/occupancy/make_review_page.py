"""Track 2: verification page for the automatic occupancy truth (auto_gt.py).

Two kinds of seconds, mixed and in time order, with nothing shown about the models' answers:
  disagree   every second where YOLO11s-seg and SegFormer-ADE20k disagree (occupied = >= 50 px in the area)
  audit      13 random seconds per recording (seed 11) where the two models agree -> error rate of the agreed truth
Seconds inside the 6 hand-labelled windows are skipped (already labelled).

    .venv-vjepa/bin/python experiments/occupancy/make_review_page.py
Writes data/occupancy_gt/review.html (+ frames); the page saves occupancy_review_labels.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from make_gt_page import PAGE, H, W  # noqa: E402

AUTO = ROOT / "data" / "occupancy_auto"
GT = ROOT / "data" / "occupancy_gt"
PER_REC = 13


def main() -> int:
    hand = json.load(open(GT / "items.json"))
    hand_win = {}
    for x in hand:
        a, b = hand_win.get(x["recording"], (1e9, -1e9))
        hand_win[x["recording"]] = (min(a, x["t"]), max(b, x["t"]))
    import csv
    light = {r["recording"]: r["lighting"] for r in csv.DictReader(open(ROOT / "data" / "railway_crossing_stops_v2" / "annotations" / "recordings.csv"))}
    rng = np.random.default_rng(11)
    items = []
    for p in sorted(AUTO.glob("*.json")):
        rec = p.stem; d = json.loads(p.read_text())
        t = np.array(d["t"]); y = np.array(d["yolo_px"]) >= 50; s = np.array(d["segf_px"]) >= 50
        a, b = hand_win.get(rec, (1e9, -1e9))
        free = (t < a) | (t > b)
        dis = np.where((y != s) & free)[0]
        agree = np.where((y == s) & free)[0]
        aud = rng.choice(agree, min(PER_REC, len(agree)), replace=False)
        for i, kind in [(i, "disagree") for i in dis] + [(i, "audit") for i in aud]:
            items.append({"recording": rec, "t": float(t[i]), "kind": kind, "lighting": light[rec],
                          "yolo_occ": bool(y[i]), "segf_occ": bool(s[i])})
    items.sort(key=lambda x: (x["recording"], x["t"]))
    (GT / "review_frames").mkdir(exist_ok=True)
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
        cv2.imwrite(str(GT / "review_frames" / f"{iid}_raw.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 85])
        over = f.copy()
        for q, c in polys:
            cv2.fillPoly(over, [q], c)
        g = cv2.addWeighted(over, 0.18, f, 0.82, 0)
        for q, c in polys:
            cv2.polylines(g, [q], True, c, 2, cv2.LINE_AA)
        cv2.imwrite(str(GT / "review_frames" / f"{iid}.jpg"), g, [cv2.IMWRITE_JPEG_QUALITY, 85])
        x.update({"id": iid, "img": f"review_frames/{iid}.jpg", "raw": f"review_frames/{iid}_raw.jpg", "window": x["recording"]})
    (GT / "review_items.json").write_text(json.dumps(items, indent=1))                   # keeps the model answers (not shown)
    shown = [{k: v for k, v in x.items() if k not in ("kind", "yolo_occ", "segf_occ")} for x in items]
    page = PAGE.replace("__ITEMS__", json.dumps(shown)).replace('"occupancy-gt-v1"', '"occupancy-review-v1"')
    page = page.replace("occupancy_labels.json", "occupancy_review_labels.json").replace("(window ${x.window})", "")
    (GT / "review.html").write_text(page)
    n_dis = sum(x["kind"] == "disagree" for x in items)
    print(f"{len(items)} frames to review: {n_dis} disagreements + {len(items) - n_dis} audit -> {GT / 'review.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
