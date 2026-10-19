"""Tier 1 #3 (E7 on v4): a learned clip classifier on geometry features, with and without the E29 V-JEPA / ResNet scores.

Each scorable v4 clip (on the tracks / too close / safe) gets features from the E8 stops (YOLO11n, IoU >= 0.5 grouping)
that overlap it and stood still for >= 3 s: longest standing-still time, largest rail overlap and smallest distance to the rail (old zone and
redrawn zone, box bottom quarter), largest too-close-area overlap, and whether any stop is >= 3 s. Optionally the E29
per-second scores (bank distance and classifier probability, V-JEPA and ResNet-18; both computed without the clip's
recording) held for 3 s: max and mean over the clip.
Gradient boosting, leave-one-recording-out; merged policy (alarm-worthy vs safe) and on-track vs rest.
Compared with the E8 rule at clip level (an E8 alarm overlaps the clip).

    .venv-vjepa/bin/python experiments/v4_checks/learned_v4.py
Writes experiments/v4_checks/learned_v4_results.md
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.argv = [sys.argv[0]]
sys.path.insert(0, str(ROOT / "experiments" / "railwayvids" / "geometry"))
import error_audit as A  # noqa: E402
import fix2_zones as Z  # noqa: E402

DS = ROOT / "data" / "railway_crossing_stops_v4"
SC = ROOT / "data" / "vjepa_normal" / "scores"


def cls_of(sub):
    return "on" if sub in A.ON else "close" if sub in A.CLOSE_SUB else "safe" if sub in A.SAFE else None


def main() -> int:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import f1_score, roc_auc_score
    segs = [s for s in csv.DictReader(open(DS / "annotations" / "segments.csv")) if cls_of(s["sublabel"])]
    recs = sorted({s["recording"] for s in segs})
    stops, zm, odz = {}, {}, {}
    for r in recs:
        cl = A.clusters(r, json.loads((A.WORK / "yolo_full" / f"{r}.json").read_text())["frames"])
        rail, dt, appr = Z.masks(json.loads((Z.Z2 / f"{r}.json").read_text()))
        orail, odt = A.zone(r)[:2]
        rows = []
        for c in cl:
            x1, y1, x2, y2 = c["box"]; h = max(1.0, y2 - y1)
            ys, xs = np.mgrid[int(np.clip(y2 - 0.25 * h, 0, 719)):int(np.clip(y2, 1, 720)), int(np.clip(x1, 0, 1279)):int(np.clip(x2, 1, 1280))]
            ys, xs = ys.ravel(), xs.ravel()
            if not len(ys):
                continue
            rows.append((c["start"], c["last"], c["dur"], float((orail[ys, xs] > 0).mean()), float(odt[ys, xs].min()) / h,
                         float((rail[ys, xs] > 0).mean()), float(dt[ys, xs].min()) / h, float((appr[ys, xs] > 0).mean()),
                         c["start"] + A.STAT if c["dur"] >= A.STAT and c["kind"] else None, c["kind"]))
        stops[r] = rows
    sc = {r: dict(np.load(SC / f"{r}.npz")) for r in recs}
    X_geo, X_all, y_m, y_on, groups, e8, e8on = [], [], [], [], [], [], []
    for s in segs:
        r = s["recording"]; a, b = float(s["event_start_s"]), float(s["event_end_s"])
        st = [x for x in stops[r] if A.overlaps(x[0], x[1], a, b)]
        lg = [x for x in st if x[2] >= A.STAT]                        # vehicles standing still >= 3 s, as in E8
        if lg:
            g = [max(x[2] for x in lg), max(x[3] for x in lg), min(x[4] for x in lg), max(x[5] for x in lg),
                 min(x[6] for x in lg), max(x[7] for x in lg), 1.0]
        else:
            g = [max([x[2] for x in st], default=0), 0, 10, 0, 10, 0, 0.0]
        t = sc[r]["t"]; sel = (t >= a - 1) & (t <= b + 1)
        extra = []
        for k in ("bank_vjepa_p3", "clf_vjepa_p3", "bank_resnet_p3", "clf_resnet_p3"):
            v = sc[r][k][sel] if sel.any() else np.array([0.0])
            extra += [float(np.nanmax(v)), float(np.nanmean(v))]
        X_geo.append(g); X_all.append(g + extra)
        c = cls_of(s["sublabel"]); y_m.append(c in ("on", "close")); y_on.append(c == "on"); groups.append(r)
        e8.append(any(x[8] is not None and A.overlaps(x[8], x[1], a, b, 1.0) for x in st))
        e8on.append(any(x[8] is not None and x[9] == "on" and A.overlaps(x[8], x[1], a, b, 1.0) for x in st))
    X_geo, X_all = np.array(X_geo), np.array(X_all)
    y_m, y_on, groups, e8, e8on = np.array(y_m), np.array(y_on), np.array(groups), np.array(e8), np.array(e8on)
    L = ["# E7 on v4: learned clip classifier, geometry with and without V-JEPA / ResNet scores (leave-one-recording-out)", "",
         f"{len(segs)} scorable clips ({int(y_on.sum())} on the tracks, {int(y_m.sum() - y_on.sum())} too close, "
         f"{int((~y_m).sum())} safe), {len(recs)} recordings.", "",
         "| Task | Method | F1 | Recall | Precision | Safe clips alarmed | AUC |", "|---|---|---|---|---|---|---|"]
    for task, y in (("merged (alarm-worthy vs safe)", y_m), ("on the tracks vs rest", y_on)):
        if True:
            p = e8 if task.startswith("merged") else e8on
            L.append(f"| {task} | E8 rule (alarm overlaps the clip) | {f1_score(y, p):.2f} | {p[y].mean():.2f} | {y[p].mean():.2f} | "
                     f"{p[~y].mean():.2f} | — |")
        for name, X in (("gradient boosting, geometry", X_geo), ("gradient boosting, geometry + V-JEPA / ResNet scores", X_all)):
            prob = np.zeros(len(y))
            for r in recs:
                tr, te = groups != r, groups == r
                m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=3, random_state=0).fit(X[tr], y[tr])
                prob[te] = m.predict_proba(X[te])[:, 1]
            p = prob >= 0.5
            L.append(f"| {task} | {name} | {f1_score(y, p):.2f} | {p[y].mean():.2f} | {y[p].mean():.2f} | {p[~y].mean():.2f} | "
                     f"{roc_auc_score(y, prob):.2f} |")
    text = "\n".join(L)
    print(text)
    (HERE / "learned_v4_results.md").write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
