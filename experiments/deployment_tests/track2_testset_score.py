"""Tier 2 #11b: Track 2 detectors on the fresh hand-labelled test set (345 random seconds, no model chose them).

Labels: data/occupancy_test_labels.json (S. Chuprov). Per second, occupied vs clear (unsure left out). Scored:
  automatic truth   truth_v1 at the same second (two segmentation models agreeing + earlier review) - its real error rate
  segmentation      the 11 models of E25 on the same frame (>= 50 object pixels in the area, 960x540)
  YOLO rules        YOLO11n and YOLO11m (960 px, conf 0.25) on the full-resolution frame: box bottoms (>= 5% of the bottom
                    quarter in the area) and any part of a box in the area
  change scores     E29 per-second scores (V-JEPA 2 / ResNet-18; old, clear, bank, classifier): AUC only
By lighting as well.

    .venv-vjepa/bin/python experiments/deployment_tests/track2_testset_score.py
Writes experiments/deployment_tests/track2_testset_results.md (segmentation outputs cached in data/occupancy_gt/test_seg_cache.json)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.argv_saved = list(sys.argv); sys.argv = [sys.argv[0]]
sys.path.insert(0, str(ROOT / "experiments" / "occupancy"))
import seg_models as S  # noqa: E402

E = S.E
GT = ROOT / "data" / "occupancy_gt"
CACHE = GT / "test_seg_cache.json"
SC = ROOT / "data" / "vjepa_normal" / "scores"
VEH = {"person", "bicycle", "car", "motorcycle", "bus", "truck"}


def main() -> int:
    from sklearn.metrics import roc_auc_score
    lab = {x["id"]: x["label"] for x in json.load(open(ROOT / "data" / "occupancy_test_labels.json"))["labels"]}
    items = [x for x in json.load(open(GT / "test_items.json")) if lab.get(x["id"]) in ("occupied", "clear")]
    y = np.array([lab[x["id"]] == "occupied" for x in items])
    light = np.array([x["lighting"] for x in items])
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    areas = {r: S.area_masks(r) for r in {x["recording"] for x in items}}
    for name in S.ALL + ["yolo11n-det", "yolo11m-det"]:
        c = cache.setdefault(name, {})
        todo = [x for x in items if x["id"] not in c]
        if not todo:
            continue
        if name.endswith("-det"):
            from ultralytics import YOLO
            m = YOLO(str(ROOT / "weights" / name.replace("-det", ".pt")))
            caps = {}
            for x in todo:
                rec = x["recording"]; site, nm = rec.split("_", 1)
                if rec not in caps:
                    caps[rec] = cv2.VideoCapture(str(ROOT / "data" / "railwayvids" / site / "unclipped" / f"{nm}.MP4"))
                cap = caps[rec]; cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(x["t"] * (cap.get(cv2.CAP_PROP_FPS) or 30))))
                ok, f = cap.read()
                r = m.predict(f, imgsz=960, conf=0.25, verbose=False, device="mps")[0]
                c[x["id"]] = [[*map(float, b.xyxy[0].tolist()), m.names[int(b.cls)]] for b in r.boxes if m.names[int(b.cls)] in VEH]
        else:
            model = S.build(name)
            for x in todo:
                c[x["id"]] = model(cv2.imread(str(GT / x["raw"])), areas[x["recording"]])
            del model
        CACHE.write_text(json.dumps(cache))
        print(f"{name}: done", flush=True)

    def rates(flag, sel=None):
        sel = np.ones(len(y), bool) if sel is None else sel
        f, t = flag[sel], y[sel]
        return f"{f[t].mean():.2f}", f"{f[~t].mean():.0%}" if (~t).any() else "—", f"{(f == t).mean():.0%}"

    full = {}
    for name in ("yolo11n-det", "yolo11m-det"):
        for rule in ("foot5", "box"):
            fl = []
            for x in items:
                m = E.area_mask(x["recording"]) > 0; hit = False
                for x1, y1, x2, y2, cls in cache[name][x["id"]]:
                    fy1 = y2 - 0.25 * (y2 - y1) if rule == "foot5" else y1
                    sl = m[int(max(0, fy1)):int(min(720, max(fy1 + 1, y2))), int(max(0, x1)):int(min(1280, max(x1 + 1, x2)))]
                    if sl.size and sl.mean() >= (0.05 if rule == "foot5" else 1e-9):
                        hit = True; break
                fl.append(hit)
            full[f"{name.replace('-det', '')} box {'bottoms' if rule == 'foot5' else 'any part'}"] = np.array(fl)
    truth = json.loads((GT / "truth_v1.json").read_text())
    tv = np.array([truth[x["recording"]]["occ"][int(np.argmin(np.abs(np.array(truth[x["recording"]]["t"]) - x["t"])))] == 1 for x in items])
    n_occ, n_clr = int(y.sum()), int((~y).sum())
    L = ["# Tier 2 #11b: Track 2 on the fresh hand-labelled test set", "",
         f"{len(items)} random seconds (15 per recording, none labelled before): {n_occ} occupied, {n_clr} clear; "
         f"day {int((light == 'day').sum())}, dusk {int((light == 'dusk').sum())}, night {int((light == 'night').sum())}.", "",
         "| Method | Occupied found | Clear wrongly occupied | Accuracy | Night: found / wrongly occupied |", "|---|---|---|---|---|"]
    rows = [("**automatic truth (truth_v1)**", tv)] + [(k, v) for k, v in full.items()] + \
           [(n, np.array([cache[n][x["id"]] >= 50 for x in items])) for n in S.ALL]
    for name, fl in rows:
        a = rates(fl); nt = rates(fl, light == "night")
        L.append(f"| {name} | {a[0]} | {a[1]} | {a[2]} | {nt[0]} / {nt[1]} |")
    L += ["", "Change scores (one value per second; AUC occupied vs clear, 1 = perfect):", "",
          "| Score | V-JEPA 2 | ResNet-18 |", "|---|---|---|"]
    sc = {r: dict(np.load(SC / f"{r}.npz")) for r in {x["recording"] for x in items}}
    for k, lbl in (("old", "40 moments, same video"), ("clear", "clear normal"), ("bank", "clear + traffic bank"), ("clf", "classifier")):
        cells = []
        for m in ("vjepa", "resnet"):
            v = np.array([sc[x["recording"]][f"{k}_{m}"][int(np.argmin(np.abs(sc[x["recording"]]["t"] - x["t"])))] for x in items], float)
            ok = ~np.isnan(v)
            cells.append(f"{roc_auc_score(y[ok], v[ok]):.2f}")
        L.append(f"| {lbl} | {cells[0]} | {cells[1]} |")
    text = "\n".join(L)
    print(text)
    (HERE / "track2_testset_results.md").write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
