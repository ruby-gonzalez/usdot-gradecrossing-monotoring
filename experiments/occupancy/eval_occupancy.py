"""Track 2 (crossing OCCUPIED) evaluation against the hand labels (data/occupancy_labels.json, 600 frames, 1 per second).

Area = rail zone + too-close areas (data/zones_v2). Truth: occupied / clear per second (unsure left out).
Alert rule (user's definition): occupied seconds, gaps <= 2 s merged, alert while an episode has lasted >= 3 s.

Methods, per labelled second:
  yolo_foot      YOLO11n (E8 detections, 5 fps), any class: bottom quarter of a box overlaps the area
  yolo_foot5     as yolo_foot, but >= 5 % of the footprint must be inside the area (the Track-1 overlap rule)
  yolo_box       YOLO11n, any class: any part of a box overlaps the area (David's "box touches the zone")
  seg_mask       YOLO11m-seg (COCO) on the labelled frame: any mask pixels in the area
  occ_cells      occupancy monitor, raw changed cells (E14): mean over the area's 16x16 patches   (score)
  pixel          pixel difference vs the recording's normal (E14): max over area patches           (score)
  resnet         ResNet-18 features vs normal (E14): max over area patches                          (score)
  vjepa          V-JEPA 2 distance to normal (E5): max over area patches                            (score)
  subsense       SuBSENSE foreground share (Gael's masks, E13/E14; 10th recordings only): mean       (score)
  track1_stop    reference: the Track-1 stopped-vehicle alarms (E8 YOLO geometry, merged policy)
Score methods get a threshold: chosen on one crossing and applied to the other (honest), and the best one (optimistic).

    .venv-vjepa/bin/python experiments/occupancy/eval_occupancy.py
Writes experiments/occupancy/occupancy_results.md
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.argv = [sys.argv[0]]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments" / "railwayvids" / "geometry"))
import error_audit as A  # noqa: E402

GT = ROOT / "data" / "occupancy_gt"
ANOM = ROOT / "data" / "anomaly"


def area_mask(rec):
    z = json.loads((ROOT / "data" / "zones_v2" / f"{rec}.json").read_text())
    m = np.zeros((720, 1280), np.uint8)
    for p in [z["rail"]] + z["approach"]:
        cv2.fillPoly(m, [np.round(np.float32(p)).astype(np.int32)], 255)
    return m


def patch_grid(m):
    small = cv2.resize(m, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    return small.reshape(16, 16, 16, 16).mean(axis=(1, 3)) >= 0.3


def alert_seq(times, occ):
    """Per-second occupied flags -> per-second alert flags (episodes with gaps <= 2 s, alert once >= 3 s long)."""
    times = np.asarray(times); occ = np.asarray(occ, bool)
    alert = np.zeros(len(times), bool)
    idx = np.where(occ)[0]
    if not len(idx):
        return alert
    groups, cur = [], [idx[0]]
    for i in idx[1:]:
        if times[i] - times[cur[-1]] <= 3.0:
            cur.append(i)
        else:
            groups.append(cur); cur = [i]
    groups.append(cur)
    for g in groups:
        start = times[g[0]]
        for i in range(g[0], g[-1] + 1):
            if times[i] - start >= 2.0:          # third second of the episode onwards
                alert[i] = True
    return alert


def frame_metrics(y, p):
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    tp, fp, fn, tn = (y & p).sum(), (~y & p).sum(), (y & ~p).sum(), (~y & ~p).sum()
    rec, prec = tp / max(1, tp + fn), tp / max(1, tp + fp)
    return {"recall": rec, "precision": prec, "F1": 2 * rec * prec / max(1e-9, rec + prec), "clear_flagged": fp / max(1, fp + tn),
            "acc": (tp + tn) / max(1, len(y))}


def main() -> int:
    labels = {x["id"]: x["label"] for x in json.load(open(ROOT / "data" / "occupancy_labels.json"))["labels"]}
    items = [x for x in json.load(open(GT / "items.json")) if labels.get(x["id"]) in ("occupied", "clear")]
    recs = sorted({x["recording"] for x in items})
    masks = {r: area_mask(r) for r in recs}
    grids = {r: patch_grid(masks[r]) for r in recs}
    yolo = {r: json.loads((A.WORK / "yolo_full" / f"{r}.json").read_text())["frames"] for r in recs}
    ytimes = {r: np.array([f["t"] for f in yolo[r]]) for r in recs}

    def yolo_flag(r, t, mode):
        i = int(np.argmin(np.abs(ytimes[r] - t)))
        if abs(ytimes[r][i] - t) > 0.25:
            return False
        for x1, y1, x2, y2, cls, conf in yolo[r][i]["boxes"]:
            fy1 = y2 - 0.25 * (y2 - y1) if mode in ("foot", "foot5") else y1
            sl = masks[r][int(max(0, fy1)):int(min(720, max(fy1 + 1, y2))), int(max(0, x1)):int(min(1280, max(x1 + 1, x2)))]
            if sl.size and (sl > 0).mean() >= (0.05 if mode in ("foot5", "box5") else 1e-9):
                return True
        return False
    # YOLO11m-seg on the labelled frames (cached)
    seg_cache = GT / "seg_cache.json"
    seg = json.loads(seg_cache.read_text()) if seg_cache.exists() else {}
    if any(x["id"] not in seg for x in items):
        try:
            import certifi
            os.environ.setdefault("SSL_CERT_FILE", certifi.where())
        except ImportError:
            pass
        from ultralytics import YOLO
        model = YOLO(str(ROOT / "weights" / "yolo11m-seg.pt"))
        for x in items:
            if x["id"] in seg:
                continue
            img = cv2.imread(str(GT / x["raw"]))
            out = model.predict(img, imgsz=960, conf=0.25, verbose=False, retina_masks=True, device="mps")[0]
            px = 0
            if out.masks is not None:
                am = cv2.resize(masks[x["recording"]], (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
                for mk in out.masks.data.cpu().numpy():
                    mk = mk > 0.5
                    if mk.shape != am.shape:
                        mk = cv2.resize(mk.astype(np.uint8), (am.shape[1], am.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
                    px += int((mk & am).sum())
            seg[x["id"]] = px
        seg_cache.write_text(json.dumps(seg))

    def window_score(name, r, t, agg):
        p = ANOM / name / f"{r}.npz" if name != "vjepa" else A.WORK / "scan" / f"{r}.npz"
        if not p.exists():
            return None
        d = np.load(p); i = int(np.argmin(np.abs(d["t"] - t)))
        if abs(d["t"][i] - t) > 0.6:
            return None
        v = d["dist"][i][grids[r]]
        return float(v.mean() if agg == "mean" else v.max())

    y = np.array([labels[x["id"]] == "occupied" for x in items])
    site = np.array([x["recording"].split("_")[0] for x in items])
    flags = {"yolo_foot": np.array([yolo_flag(x["recording"], x["t"], "foot") for x in items]),
             "yolo_foot5": np.array([yolo_flag(x["recording"], x["t"], "foot5") for x in items]),
             "yolo_box": np.array([yolo_flag(x["recording"], x["t"], "box") for x in items]),
             "seg_mask": np.array([seg[x["id"]] >= 50 for x in items])}
    scores = {"seg_mask (pixels)": np.array([seg[x["id"]] for x in items], float),
              "occ_cells": [window_score("occupancy_changed", x["recording"], x["t"], "mean") for x in items],
              "pixel": [window_score("pixel", x["recording"], x["t"], "max") for x in items],
              "resnet": [window_score("resnet_cos", x["recording"], x["t"], "max") for x in items],
              "vjepa": [window_score("vjepa", x["recording"], x["t"], "max") for x in items],
              "subsense": [window_score("subsense", x["recording"], x["t"], "mean") for x in items]}
    t1 = {}
    for r in recs:
        cl = A.clusters(r, yolo[r])
        t1[r] = A.merge([(c["start"] + A.STAT, c["last"]) for c in cl if c["dur"] >= A.STAT and c["kind"]])
    flags["track1_stop"] = np.array([any(a - 0.5 <= x["t"] <= b + 0.5 for a, b in t1[x["recording"]]) for x in items])

    order = sorted(range(len(items)), key=lambda i: (items[i]["recording"], items[i]["t"]))

    def alerts(flag):
        out = np.zeros(len(items), bool)
        for r in recs:
            ii = [i for i in order if items[i]["recording"] == r]
            out[ii] = alert_seq([items[i]["t"] for i in ii], flag[ii])
        return out
    ya = alerts(y)

    def alert_metrics(pa):
        rec_t = (ya & pa).sum() / max(1, ya.sum()); false_t = (~ya & pa).sum() / max(1, (~ya).sum())
        # episode recall and latency (seconds from the truth alert onset to the method's first alert second in it)
        eps, lat = [], []
        for r in recs:
            ii = [i for i in order if items[i]["recording"] == r]
            run = []
            for i in ii + [None]:
                if i is not None and ya[i]:
                    run.append(i); continue
                if run:
                    hit = [k for k in run if pa[k]]
                    eps.append(bool(hit))
                    if hit:
                        lat.append(items[hit[0]]["t"] - items[run[0]]["t"])
                    run = []
        return {"time_recall": rec_t, "false_time": false_t, "ep_recall": np.mean(eps) if eps else 0, "n_ep": len(eps),
                "latency": np.median(lat) if lat else float("nan")}

    L = ["# Track 2: crossing OCCUPIED, against hand labels", "",
         f"{len(items)} labelled seconds (occupied {y.sum()}, clear {(~y).sum()}; 1 unsure left out) in 6 windows of 100 s "
         f"(10th: day, dusk, night; bicentennial: day x2, night). Area = rail zone + too-close areas.", "",
         f"Truth alert (occupied >= 3 s, gaps <= 2 s): {ya.sum()} s in alert, {(~ya).sum()} s not; "
         f"{alert_metrics(ya)['n_ep']} alert episodes. A method that always says 'occupied' would get frame recall 1.00 and flag 100% of clear seconds.", "",
         "## Fixed-rule methods", "",
         "| Method | Frame recall | Frame precision | Clear seconds flagged | Alert time covered | Alert time when truth is not alerting | Alert episodes caught | Median latency |",
         "|---|---|---|---|---|---|---|---|"]
    for name, f in flags.items():
        fm, am = frame_metrics(y, f), alert_metrics(alerts(f))
        L.append(f"| {name} | {fm['recall']:.2f} | {fm['precision']:.2f} | {fm['clear_flagged']:.0%} | {am['time_recall']:.0%} | "
                 f"{am['false_time']:.0%} | {am['ep_recall']:.0%} ({am['n_ep']}) | {am['latency']:.0f} s |")
    L += ["", "## Score methods (threshold needed)", "",
          "AUC = how well the score ranks occupied above clear seconds (0.5 = chance). 'Cross-site' = threshold giving frame "
          "recall >= 0.95 on one crossing, applied to the other.", "",
          "| Method | n | AUC | Cross-site: frame recall / clear flagged (set on 10th -> bic; bic -> 10th) | Best threshold: alert time covered / false alert time |",
          "|---|---|---|---|---|"]
    for name, s in scores.items():
        s = np.array([np.nan if v is None else v for v in s], float)
        ok = ~np.isnan(s)
        if ok.sum() < 20 or len(set(y[ok])) < 2:
            continue
        auc = roc_auc_score(y[ok], s[ok])
        cross = []
        for tr, te in (("10th", "bicentennial"), ("bicentennial", "10th")):
            m_tr, m_te = ok & (site == tr), ok & (site == te)
            if m_tr.sum() < 10 or m_te.sum() < 10 or y[m_tr].sum() < 3:
                cross.append("—"); continue
            th = np.quantile(s[m_tr & y], 0.05)
            fm = frame_metrics(y[m_te], s[m_te] >= th)
            cross.append(f"{fm['recall']:.2f} / {fm['clear_flagged']:.0%}")
        best = None
        for th in np.unique(np.quantile(s[ok], np.linspace(0.01, 0.99, 99))):
            pa = alerts(np.where(ok, s >= th, False))
            am = alert_metrics(pa)
            key = am["time_recall"] - am["false_time"]
            if best is None or key > best[0]:
                best = (key, am)
        L.append(f"| {name} | {ok.sum()} | {auc:.2f} | {cross[0]}; {cross[1]} | {best[1]['time_recall']:.0%} / {best[1]['false_time']:.0%} |")
    L.append("")
    text = "\n".join(L)
    print(text)
    (HERE / "occupancy_results.md").write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
