"""E34: how to pool the V-JEPA 2 patch features of the zone into one vector per second.

So far (E29-E33) a second = mean + max over all area patches (rail zone + too-close areas) + the clear-view distance.
Here, the same task and data as E32 (v4 labels, leave-one-recording-out), changing only the pooling:
  area mean / median / max / mean+max (E32) / median+max      over all area patches
  box: mean+max          only area patches under a YOLO vehicle box (E8 detections, any frame within +-1 s; a patch counts
                         when >= 20% of its 80x45 px cell is covered); zeros + a "no box" flag when there is none
  footprint: mean+max    the same with the bottom quarter of each box only (where the vehicle meets the road, as E8)
  area + box             E32's area mean+max and the box mean+max side by side
Every variant also gets the clear-view distance (scores/ cache). The time axis is unchanged: each patch token is
already the average over the 16 frames of its window (changing that needs a new extraction).
Classifiers: logistic regression (E29) and kNN k=50 (best CHECK queue, check_queue_models.py). Scored:
  per-second AUC danger vs safe, danger vs normal traffic;
  on the tracks vs too close: a second logistic regression trained on danger seconds only (leave-one-recording-out);
  as the CHECK queue (threshold 0.5 for LR, 0.6 for kNN; no YOLO alarm within 1 s): events added, items/h, per 10 items.

    .venv-vjepa/bin/python experiments/vjepa_normal/pooling.py
Writes experiments/vjepa_normal/pooling_results.md
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.argv = [sys.argv[0]]
sys.path.insert(0, str(HERE))
import classifiers as C  # noqa: E402

Z, A = C.Z, C.A
VEH = {"car", "truck", "bus", "motorcycle", "bicycle", "train"}
VARIANTS = ["area mean", "area median", "area max", "area mean+max (E32)", "area median+max", "box: mean+max",
            "footprint: mean+max", "area mean+max + box mean+max"]


def box_cover(rec, t, rows, cols, foot=False):
    """(W, P) bool: area patch covered >= 20% by a vehicle box (or its bottom quarter) in any frame within +-1 s."""
    fr = json.loads((A.WORK / "yolo_full" / f"{rec}.json").read_text())["frames"]
    ft = np.array([f["t"] for f in fr])
    x0, y0 = cols * 80.0, rows * 45.0
    per_frame = []
    for f in fr:
        cov = np.zeros(len(rows), bool)
        for x1, y1, x2, y2, cls, conf in f["boxes"]:
            if cls not in VEH:
                continue
            if foot:
                y1 = y2 - 0.25 * (y2 - y1)
            ix = np.clip(np.minimum(x2, x0 + 80) - np.maximum(x1, x0), 0, None)
            iy = np.clip(np.minimum(y2, y0 + 45) - np.maximum(y1, y0), 0, None)
            cov |= ix * iy >= 0.2 * 80 * 45
        per_frame.append(cov)
    per_frame = np.array(per_frame)
    out = np.zeros((len(t), len(rows)), bool)
    for k, x in enumerate(t):
        sel = np.abs(ft - x) <= 1.0
        if sel.any():
            out[k] = per_frame[sel].any(0)
    return out


def masked_meanmax(f, m):
    """f (W, P, D), m (W, P) -> (W, 2D + 1): mean and max over the masked patches, zeros + flag 1 where none."""
    W, P, D = f.shape
    out = np.zeros((W, 2 * D + 1), np.float32)
    for k in range(W):
        if m[k].any():
            g = f[k, m[k]]; out[k, :D] = g.mean(0); out[k, D:2 * D] = g.max(0)
        else:
            out[k, -1] = 1.0
    return out


def load():
    data, segs, recs = C.load("vjepa")          # labels, keep mask, clear distance (pooled[:, -1])
    for r in recs:
        d = np.load(Z.FE / f"{r}.npz")
        f = Z.unit(d["vjepa"].astype(np.float32))
        clear = data[r]["pooled"][:, -1:]
        rows, cols = d["rows"], d["cols"]
        bm, fm = box_cover(r, data[r]["t"], rows, cols), box_cover(r, data[r]["t"], rows, cols, foot=True)
        mean, med, mx = f.mean(1), np.median(f, 1), f.max(1)
        box, foot = masked_meanmax(f, bm), masked_meanmax(f, fm)
        data[r]["var"] = {
            "area mean": np.c_[mean, clear], "area median": np.c_[med, clear], "area max": np.c_[mx, clear],
            "area mean+max (E32)": np.c_[mean, mx, clear], "area median+max": np.c_[med, mx, clear],
            "box: mean+max": np.c_[box, clear], "footprint: mean+max": np.c_[foot, clear],
            "area mean+max + box mean+max": np.c_[mean, mx, box, clear]}
        data[r]["has_box"] = bm.any(1); data[r]["has_foot"] = fm.any(1)
        del data[r]["patch_lab"], data[r]["pooled"]
        print(r, flush=True)
    return data, segs, recs


def main() -> int:
    tic = time.perf_counter()
    data, segs, recs = load()
    import csv
    hours = sum(float(x["duration_s"]) for x in csv.DictReader(open(C.DS / "annotations" / "recordings.csv"))) / 3600
    e8 = C.e8_alarms(recs)
    lab = np.concatenate([data[r]["lab"][data[r]["keep"]] for r in recs])
    hb = np.concatenate([data[r]["has_box"][data[r]["keep"]] for r in recs])
    hf = np.concatenate([data[r]["has_foot"][data[r]["keep"]] for r in recs])
    L = ["# E34: pooling the V-JEPA 2 zone patches (v4 labels, leave-one-recording-out)", "",
         "Seconds with at least one area patch under a YOLO vehicle box (any frame within +-1 s): " +
         ", ".join(f"{c} {np.mean(hb[lab == c]):.0%}" for c in C.CLASSES) + "; under a box's bottom quarter: " +
         ", ".join(f"{c} {np.mean(hf[lab == c]):.0%}" for c in C.CLASSES) + ".", "",
         "| Pooling | Classifier | AUC danger vs safe | vs normal traffic | On the tracks vs too close (LR on danger seconds) | "
         "CHECK: events added · items/h · per 10 items | YOLO + CHECK recall |", "|---|---|---|---|---|---|---|"]
    for v in VARIANTS:
        # on the tracks vs too close
        sc_oc = {}
        for r in recs:
            tr = [o for o in recs if o != r]
            X = np.concatenate([data[o]["var"][v][np.isin(data[o]["lab"], ["on", "close"])] for o in tr])
            y = np.concatenate([data[o]["lab"][np.isin(data[o]["lab"], ["on", "close"])] == "on" for o in tr]).astype(int)
            te = np.isin(data[r]["lab"], ["on", "close"])
            if te.any():
                sc_oc[r] = (C.make("logistic regression (E29)").fit(X, y).predict_proba(data[r]["var"][v][te])[:, 1], data[r]["lab"][te] == "on")
        s_oc = np.concatenate([a for a, _ in sc_oc.values()]); y_oc = np.concatenate([b for _, b in sc_oc.values()])
        auc_oc = Z.auc(s_oc[y_oc], s_oc[~y_oc])
        for cname, mk, thr in (("logistic regression", lambda: C.make("logistic regression (E29)"), 0.5),
                               ("kNN k=50", lambda: _knn(50), 0.6)):
            scores = {}
            for r in recs:
                tr = [o for o in recs if o != r]
                X = np.concatenate([data[o]["var"][v][data[o]["keep"]] for o in tr])
                y = np.concatenate([np.isin(data[o]["lab"][data[o]["keep"]], ["close", "on"]) for o in tr]).astype(int)
                scores[r] = C.score_of(mk().fit(X, y), data[r]["var"][v])
            s = C.evaluate(data, segs, recs, scores, thr, e8, hours)
            row = (f"| {v} | {cname} | {s['auc']:.3f} | {s['auc_traffic']:.3f} | {auc_oc:.3f} | "
                   f"+{s['check_added']} · {s['check_items_h']:.1f} · {10 * s['check_added'] / max(1e-9, s['check_items_h'] * hours):.1f} | "
                   f"{s['cum_recall']:.2f} |")
            L.append(row); print(row, f"{time.perf_counter() - tic:.0f} s", flush=True)
            (HERE / "pooling_results.md").write_text("\n".join(L) + "\n")
    L += ["", "The on-vs-close column uses the same pooling with a classifier trained on danger seconds only; it does not "
          "depend on the danger classifier in that row. YOLO + geometry alone: recall 0.90 at 2.1 false alarms/h.", ""]
    (HERE / "pooling_results.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


def _knn(k):
    from sklearn.decomposition import PCA
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import Normalizer, StandardScaler
    return make_pipeline(StandardScaler(), PCA(128, random_state=0), Normalizer(), KNeighborsClassifier(k, weights="distance"))


if __name__ == "__main__":
    raise SystemExit(main())
