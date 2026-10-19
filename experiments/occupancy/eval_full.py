"""Track 2 on all 3.8 h: verified occupancy truth + scoring of the occupancy methods.

Truth per second (data/occupancy_gt/truth_v1.json):
  hand      the 600 hand-labelled seconds (occupancy_labels.json)
  reviewed  the 581 reviewed seconds: all YOLO11s-seg / SegFormer disagreements + 299 audit seconds (occupancy_review_labels.json)
  agreed    every other second: YOLO11s-seg and SegFormer-ADE20k agree (audited error 1.7%, 95% CI 0.7-3.9%)
Unsure seconds are left out.

Methods (per second; area = rail zone + too-close areas; alert = occupied >= 3 s with gaps <= 2 s):
  yolo_foot5   YOLO11n (E8 detections, 5 fps), any class, >= 5 % of the box's bottom quarter in the area
  yolo_box     YOLO11n, any part of a box in the area (David's rule)
  occ_cells / pixel / resnet / vjepa   class-agnostic change scores (E14 outputs); threshold set on one crossing,
               applied to the other
  track1_stop  reference: Track-1 stopped-vehicle alarms (E8)
YOLO-family methods share training data with part of the truth; compare them on the 600 hand labels too.

    .venv-vjepa/bin/python experiments/occupancy/eval_full.py
Writes data/occupancy_gt/truth_v1.json and experiments/occupancy/occupancy_full_results.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.argv = [sys.argv[0]]
sys.path.insert(0, str(HERE))
import eval_occupancy as E  # noqa: E402

A = E.A
GT = ROOT / "data" / "occupancy_gt"
AUTO = ROOT / "data" / "occupancy_auto"


def build_truth():
    hand = {x["id"]: x["label"] for x in json.load(open(ROOT / "data" / "occupancy_labels.json"))["labels"]}
    rev = {x["id"]: x["label"] for x in json.load(open(ROOT / "data" / "occupancy_review_labels.json"))["labels"]}
    truth = {}
    for p in sorted(AUTO.glob("*.json")):
        rec = p.stem; d = json.loads(p.read_text())
        occ, src = [], []
        for t, yp, sp in zip(d["t"], d["yolo_px"], d["segf_px"]):
            iid = f"{rec}_{t:.0f}"
            if iid in hand:
                v, s = hand[iid], "hand"
            elif iid in rev:
                v, s = rev[iid], "reviewed"
            elif (yp >= 50) == (sp >= 50):
                v, s = ("occupied" if yp >= 50 else "clear"), "agreed"
            else:
                v, s = "unsure", "unresolved"
            occ.append(None if v == "unsure" else int(v == "occupied")); src.append(s)
        truth[rec] = {"t": d["t"], "occ": occ, "source": src}
    (GT / "truth_v1.json").write_text(json.dumps(truth))
    return truth


def alert_from(times, occ):
    occ = np.array([0 if v is None else v for v in occ], bool)
    return E.alert_seq(times, occ)


def main() -> int:
    truth = build_truth()
    recs = sorted(truth)
    n = sum(len(v["t"]) for v in truth.values())
    srcs = {s: sum(v["source"].count(s) for v in truth.values()) for s in ("hand", "reviewed", "agreed", "unresolved")}
    occ_share = np.mean([o for v in truth.values() for o in v["occ"] if o is not None])
    hours = n / 3600
    masks = {r: E.area_mask(r) for r in recs}; grids = {r: E.patch_grid(masks[r]) for r in recs}
    yolo = {r: json.loads((A.WORK / "yolo_full" / f"{r}.json").read_text())["frames"] for r in recs}
    yt = {r: np.array([f["t"] for f in yolo[r]]) for r in recs}

    def yflag(r, t, mode):
        i = int(np.argmin(np.abs(yt[r] - t)))
        if abs(yt[r][i] - t) > 0.25:
            return False
        for x1, y1, x2, y2, cls, conf in yolo[r][i]["boxes"]:
            fy1 = y2 - 0.25 * (y2 - y1) if mode == "foot5" else y1
            sl = masks[r][int(max(0, fy1)):int(min(720, max(fy1 + 1, y2))), int(max(0, x1)):int(min(1280, max(x1 + 1, x2)))]
            if sl.size and (sl > 0).mean() >= (0.05 if mode == "foot5" else 1e-9):
                return True
        return False

    def wscore(name, r, ts):
        p = (A.WORK / "scan" / f"{r}.npz") if name == "vjepa" else (ROOT / "data" / "anomaly" / name / f"{r}.npz")
        d = np.load(p); wt = d["t"]; dist = d["dist"][:, grids[r]]
        v = dist.mean(1) if name == "occupancy_changed" else dist.max(1)
        idx = np.clip(np.searchsorted(wt, ts), 1, len(wt) - 1)
        idx = np.where(np.abs(wt[idx - 1] - ts) < np.abs(wt[idx] - ts), idx - 1, idx)
        return np.where(np.abs(wt[idx] - ts) <= 0.6, v[idx], np.nan)
    per = {}
    for r in recs:
        ts = np.array(truth[r]["t"], float)
        cl = A.clusters(r, yolo[r])
        t1 = A.merge([(c["start"] + A.STAT, c["last"]) for c in cl if c["dur"] >= A.STAT and c["kind"]])
        per[r] = {"t": ts, "truth": truth[r]["occ"], "site": r.split("_")[0],
                  "yolo_foot5": np.array([yflag(r, t, "foot5") for t in ts]), "yolo_box": np.array([yflag(r, t, "box") for t in ts]),
                  "track1_stop": np.array([any(a - 0.5 <= t <= b + 0.5 for a, b in t1) for t in ts])}
        for name in ("occupancy_changed", "pixel", "resnet_cos", "vjepa"):
            per[r][name] = wscore(name, r, ts)

    def score(flag_by_rec, subset=None):
        tp = fp = fn = tn = 0; at = ac = ft = fc = 0; eps = []; n_alerts = 0; lat = []; secs = 0
        for r in recs:
            if subset and per[r]["site"] != subset:
                continue
            t = per[r]["t"]; y = per[r]["truth"]; f = np.asarray(flag_by_rec[r], bool)
            known = np.array([v is not None for v in y]); yy = np.array([v or 0 for v in y], bool)
            tp += (yy & f & known).sum(); fp += (~yy & f & known).sum(); fn += (yy & ~f & known).sum(); tn += (~yy & ~f & known).sum()
            ya, pa = alert_from(t, y), E.alert_seq(t, f)
            at += (ya & pa).sum(); ac += ya.sum(); ft += (~ya & pa).sum(); fc += (~ya).sum(); secs += len(t)
            n_alerts += int((np.diff(np.r_[0, pa.astype(int)]) == 1).sum())
            run = []
            for i in list(range(len(t))) + [None]:
                if i is not None and ya[i]:
                    run.append(i); continue
                if run:
                    hit = [k for k in run if pa[k]]; eps.append(bool(hit))
                    if hit:
                        lat.append(t[hit[0]] - t[run[0]])
                    run = []
        h = secs / 3600
        return {"recall": tp / max(1, tp + fn), "precision": tp / max(1, tp + fp), "clear_flagged": fp / max(1, fp + tn),
                "alert_cov": at / max(1, ac), "false_alert_min_h": ft / 60 / h, "ep": np.mean(eps), "n_ep": len(eps),
                "alerts_h": n_alerts / h, "lat": np.median(lat) if lat else np.nan}
    L = ["# Track 2 on all 3.8 h: crossing OCCUPIED against the verified truth", "",
         f"{n} seconds ({hours:.2f} h) over 23 recordings. Truth sources: hand {srcs['hand']}, reviewed {srcs['reviewed']}, "
         f"agreed (YOLO11s-seg = SegFormer) {srcs['agreed']}, unresolved {srcs['unresolved']}. The area is occupied {occ_share:.0%} of the time.",
         "Estimated error of the agreed part (audit): 1.7% (95% CI 0.7-3.9%).", ""]
    ta = score({r: alert_from(per[r]["t"], per[r]["truth"]) for r in recs})
    L += [f"Truth: {ta['n_ep']} alert episodes, {ta['alerts_h']:.0f} per hour; alert time = "
          f"{sum(alert_from(per[r]['t'], per[r]['truth']).sum() for r in recs) / 60 / hours:.0f} min per hour.", "",
          "## Fixed-rule methods", "",
          "| Method | Frame recall | Frame precision | Clear seconds flagged | Alert time covered | False alert time (min/h) | Alert episodes caught | Alerts/h | Median latency |",
          "|---|---|---|---|---|---|---|---|---|"]
    for name in ("yolo_foot5", "yolo_box", "track1_stop"):
        s = score({r: per[r][name] for r in recs})
        L.append(f"| {name} | {s['recall']:.2f} | {s['precision']:.2f} | {s['clear_flagged']:.0%} | {s['alert_cov']:.0%} | "
                 f"{s['false_alert_min_h']:.1f} | {s['ep']:.0%} ({s['n_ep']}) | {s['alerts_h']:.0f} | {s['lat']:.0f} s |")
    L += ["", "## Class-agnostic change scores (threshold set on one crossing, applied to the other)", "",
          "| Method | AUC (all seconds) | Tested on | Frame recall | Clear seconds flagged | Alert time covered | False alert time (min/h) | Alert episodes caught |",
          "|---|---|---|---|---|---|---|---|"]
    for name in ("occupancy_changed", "pixel", "resnet_cos", "vjepa"):
        ys = np.concatenate([[v if v is not None else -1 for v in per[r]["truth"]] for r in recs]); xs = np.concatenate([per[r][name] for r in recs])
        ok = (ys >= 0) & ~np.isnan(xs)
        auc = roc_auc_score(ys[ok], xs[ok])
        for tr, te in (("10th", "bicentennial"), ("bicentennial", "10th")):
            sel = [r for r in recs if per[r]["site"] == tr]
            v = np.concatenate([per[r][name][[o == 1 for o in per[r]["truth"]]] for r in sel]); v = v[~np.isnan(v)]
            th = np.quantile(v, 0.05)                      # keep 95 % of occupied seconds on the tuning crossing
            s = score({r: np.nan_to_num(per[r][name], nan=-1) >= th for r in recs}, subset=te)
            L.append(f"| {name} | {auc:.2f} | {te} (set on {tr}) | {s['recall']:.2f} | {s['clear_flagged']:.0%} | {s['alert_cov']:.0%} | "
                     f"{s['false_alert_min_h']:.1f} | {s['ep']:.0%} ({s['n_ep']}) |")
    L += ["", "## By lighting (yolo_foot5)", "", "| Lighting | Frame recall | Clear seconds flagged | Alert time covered | False alert time (min/h) |", "|---|---|---|---|---|"]
    import csv
    light = {r["recording"]: r["lighting"] for r in csv.DictReader(open(ROOT / "data" / "railway_crossing_stops_v2" / "annotations" / "recordings.csv"))}
    for lt in ("day", "dusk", "night"):
        keep = [r for r in recs if light[r] == lt]
        recs_bak = recs[:]; recs[:] = keep
        s = score({r: per[r]["yolo_foot5"] for r in keep}); recs[:] = recs_bak
        L.append(f"| {lt} ({len(keep)} rec.) | {s['recall']:.2f} | {s['clear_flagged']:.0%} | {s['alert_cov']:.0%} | {s['false_alert_min_h']:.1f} |")
    text = "\n".join(L)
    print(text)
    (HERE / "occupancy_full_results.md").write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
