"""Compare alarm policies and methods on the 281 labelled segments.

Policies
  three-level : ALARM = on the tracks; WARNING = stopped too close; else nothing.
                Scored as (a) on-track detection and (b) 3-class.
  merged      : ALARM = on the tracks OR stopped too close.
Excluded from scoring: near_unspecified (no note: can't tell on/too close/safe) and unsure.

Methods
  vjepa_score   V-JEPA persistence score of the scan (current candidate score)
  duration      how long the scan flagged the segment (0 if never flagged)
  tiles         high-res (32x32) V-JEPA persistence in the zone / in a ring around it
  geometry      detector tracks: footprint on the rail band, or within ~half a vehicle length of it,
                while stationary >= 3 s (fixed rule, no training)
  learned       logistic regression / gradient boosting on all features, tested on unseen
                recordings (leave-one-recording-out) and on the unseen site (leave-one-site-out)

    .venv-vjepa/bin/python experiments/railwayvids/geometry/evaluate_policies.py
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score,  # noqa: E402
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "data" / "railwayvids_work"
DS = ROOT / "data" / "railway_crossing_stops_v1"
HERE = Path(__file__).resolve().parent
PERSIST = 3
_ARGV = __import__("sys").argv
ALLOW_MISSING = "--allow-missing" in _ARGV                       # smoke tests while extraction runs
DET = _ARGV[_ARGV.index("--detections") + 1] if "--detections" in _ARGV else "detections"
SUFFIX = "" if DET == "detections" else f"_{DET.replace('detections_', '')}"
STATIONARY_S = 3.0
CLOSE_BOX_HEIGHTS = 0.5        # "too close": footprint within half a box height of the rail band
CLASS3 = {"on_track_full": "on_track", "on_track_partial": "on_track", "on_track_slow_long": "on_track",
          "near_foul_zone": "too_close", "near_exit_side": "too_close",
          "near_behind_stop_line": "safe", "moving_normal": "safe", "moving_slow_or_brief_stop": "safe",
          "moving_cross_road": "safe"}


# ---------------------------------------------------------------- geometry helpers
_zone_cache: dict = {}
# Which zones the geometry uses (env vars, or configure() below). Default = the E8 rail band, so old results reproduce.
#   RCS_ZONES     e8     data/railwayvids_work/zones: one band over the rails per camera setup (make_zones.py)
#                 drawn  data/zones_v2: the hand-drawn rail zone + too-close areas (zone_tool, fix2_zones.py)
#   RCS_CLOSE     (drawn) dist = footprint within 0.75 box-heights of the rail zone; area = share of the footprint in a
#                 too-close area >= RCS_AREA_THR; both = either
import os as _os  # noqa: E402
ZONES = _os.environ.get("RCS_ZONES", "e8")
CLOSE = _os.environ.get("RCS_CLOSE", "dist")
AREA_THR = float(_os.environ.get("RCS_AREA_THR", "0.05"))
_appr_cache: dict = {}


def configure(zones="e8", close="dist", area_thr=0.05):
    """switch zones / too-close rule inside one process (clears the caches)"""
    global ZONES, CLOSE, AREA_THR
    ZONES, CLOSE, AREA_THR = zones, close, float(area_thr)
    _zone_cache.clear(); _appr_cache.clear()


def approach(rec: str):
    """mask of the hand-drawn too-close areas (data/zones_v2)"""
    if rec not in _appr_cache:
        z = json.loads((ROOT / "data" / "zones_v2" / f"{rec}.json").read_text())
        m = np.zeros((720, 1280), np.uint8)
        for q in z["approach"]:
            cv2.fillPoly(m, [np.round(np.float32(q)).astype(np.int32)], 255)
        _appr_cache[rec] = m
    return _appr_cache[rec]


def foot_px(rec, ys, xs, height):
    """(share of the footprint pixels in the rail zone, 'distance' in box-heights) under the current zone setting;
    with drawn zones and CLOSE = area / both, the distance is 0 when the footprint is in a too-close area enough"""
    m, dt, *_ = zone(rec)
    ov = float((m[ys, xs] > 0).mean()); d = float(dt[ys, xs].min()) / max(1.0, height)
    if ZONES == "drawn" and CLOSE in ("area", "both"):
        da = 0.0 if float((approach(rec)[ys, xs] > 0).mean()) >= AREA_THR else 99.0
        d = da if CLOSE == "area" else min(d, da)
    return ov, d


def foot_box(rec, box, f=0.25):
    x1, y1, x2, y2 = box
    fh = max(1.0, y2 - y1)
    fy1 = int(np.clip(y2 - f * fh, 0, 719)); fy2 = int(np.clip(y2, fy1 + 1, 720))
    fx1 = int(np.clip(x1, 0, 1279)); fx2 = int(np.clip(x2, fx1 + 1, 1280))
    ys, xs = np.mgrid[fy1:fy2, fx1:fx2]
    return foot_px(rec, ys.ravel(), xs.ravel(), fh)


def zone(rec: str):
    if rec not in _zone_cache:
        if ZONES == "drawn":
            poly = np.asarray(json.loads((ROOT / "data" / "zones_v2" / f"{rec}.json").read_text())["rail"], np.float32)
        else:
            poly = np.asarray(json.loads((WORK / "zones" / f"{rec}.json").read_text())["vertices"], np.float32)
        m = np.zeros((720, 1280), np.uint8)
        cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 255)
        dt = cv2.distanceTransform(255 - m, cv2.DIST_L2, 5)        # px to the zone (0 inside)
        g16 = cv2.resize(m, (16, 16), interpolation=cv2.INTER_AREA) / 255 >= 0.3
        g32 = cv2.resize(m, (32, 32), interpolation=cv2.INTER_AREA) / 255 >= 0.3
        ring16 = cv2.dilate(g16.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~g16
        ring32 = cv2.dilate(g32.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~g32
        _zone_cache[rec] = (m, dt, g16, ring16, g32, ring32)
    return _zone_cache[rec]


def persist(d: np.ndarray) -> float:
    """d: (windows, patches) -> max over patches of the PERSIST-window running minimum."""
    d = d[:, ~np.isnan(d).all(axis=0)] if d.size else d
    if d.size == 0 or d.shape[1] == 0:
        return 0.0
    if len(d) < PERSIST:
        return float(np.nanmin(d, axis=0).max())
    return float(np.nanmax(np.stack([np.nanmin(d[i:i + PERSIST], axis=0) for i in range(len(d) - PERSIST + 1)])))


def track_features(seg: dict, rec: str, t0: float, t1: float) -> dict:
    """Stationary-vehicle geometry from the detector tracks inside [t0, t1] (clip time)."""
    m, dt, *_ = zone(rec)
    det = json.loads((WORK / DET / f"{seg['segment_id']}.json").read_text())
    tracks = defaultdict(list)
    for fr in det["frames"]:
        if t0 - 1.0 <= fr["t"] <= t1 + 1.0:
            for x1, y1, x2, y2, cls, conf, tid in fr["boxes"]:
                if tid >= 0 and cls != "person":
                    tracks[tid].append((fr["t"], np.array([x1, y1, x2, y2])))
    on_dur = close_dur = 0.0
    min_dist, max_overlap, n_stat = 9.9, 0.0, 0
    for obs in tracks.values():
        obs.sort(key=lambda o: o[0])
        # longest stationary run: centre stays within 15% of box height of where the stop began
        best_run, best_boxes = 0.0, []
        start, anchor, boxes = obs[0][0], obs[0][1], [obs[0][1]]
        for t, b in obs[1:]:
            h = max(1.0, anchor[3] - anchor[1])
            c_a = ((anchor[0] + anchor[2]) / 2, (anchor[1] + anchor[3]) / 2)
            c_b = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
            if np.hypot(c_a[0] - c_b[0], c_a[1] - c_b[1]) <= 0.15 * h:
                boxes.append(b)
                if t - start > best_run:
                    best_run, best_boxes = t - start, list(boxes)
            else:
                start, anchor, boxes = t, b, [b]
        if best_run < 2.0 or not best_boxes:
            continue
        n_stat += 1
        x1, y1, x2, y2 = np.median(np.stack(best_boxes), axis=0)
        fh = y2 - y1
        fy1 = int(np.clip(y2 - 0.25 * fh, 0, 719)); fy2 = int(np.clip(y2, fy1 + 1, 720))
        fx1 = int(np.clip(x1, 0, 1279)); fx2 = int(np.clip(x2, fx1 + 1, 1280))
        foot_m = m[fy1:fy2, fx1:fx2]
        overlap = float((foot_m > 0).mean()) if foot_m.size else 0.0
        dist = float(dt[fy1:fy2, fx1:fx2].min()) / max(1.0, fh) if foot_m.size else 9.9
        max_overlap = max(max_overlap, overlap)
        min_dist = min(min_dist, dist)
        if overlap >= 0.05:
            on_dur = max(on_dur, best_run)
        elif dist <= CLOSE_BOX_HEIGHTS:
            close_dur = max(close_dur, best_run)
    return {"geo_on_dur": on_dur, "geo_close_dur": close_dur, "geo_min_dist": min_dist,
            "geo_max_overlap": max_overlap, "geo_n_stationary": n_stat}


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return inter / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def stationary_clusters(seg: dict, rec: str, t0: float, t1: float, min_iou: float = 0.5,
                        max_gap: float = 1.0) -> list[tuple[float, float, float]]:
    """Track-ID-free stationarity: a box that keeps re-appearing at the same place
    (IoU >= min_iou with where it was first seen, gaps <= max_gap s) is one stationary
    vehicle, whatever IDs the tracker gave it. Robust to ID switches, shake, brief
    occlusion. Returns (duration_s, footprint_overlap, footprint_dist_in_box_heights)."""
    m, dt, *_ = zone(rec)
    det = json.loads((WORK / DET / f"{seg['segment_id']}.json").read_text())
    clusters = []                                   # each: anchor box, start, last, boxes
    for fr in det["frames"]:
        t = fr["t"]
        if not (t0 - 1.0 <= t <= t1 + 1.0):
            continue
        for x1, y1, x2, y2, cls, conf, tid in fr["boxes"]:
            if cls == "person":
                continue
            b = np.array([x1, y1, x2, y2])
            best, best_iou = None, min_iou
            for c in clusters:
                if t - c["last"] <= max_gap:
                    v = iou(c["anchor"], b)
                    if v >= best_iou:
                        best, best_iou = c, v
            if best is None:
                clusters.append({"anchor": b, "start": t, "last": t, "boxes": [b]})
            else:
                best["last"] = t; best["boxes"].append(b)
    out = []
    for c in clusters:
        dur = c["last"] - c["start"]
        if dur < 2.0:
            continue
        x1, y1, x2, y2 = np.median(np.stack(c["boxes"]), axis=0)
        fh = y2 - y1
        fy1 = int(np.clip(y2 - 0.25 * fh, 0, 719)); fy2 = int(np.clip(y2, fy1 + 1, 720))
        fx1 = int(np.clip(x1, 0, 1279)); fx2 = int(np.clip(x2, fx1 + 1, 1280))
        foot = m[fy1:fy2, fx1:fx2]
        out.append((float(dur), float((foot > 0).mean()), float(dt[fy1:fy2, fx1:fx2].min()) / max(1.0, fh)))
    return out


def rule_v2(clusters, close_thr: float | None) -> tuple[bool, float]:
    """(alarm, score). close_thr None = on-track only."""
    on = max((d for d, ov, _ in clusters if ov >= 0.05), default=0.0)
    close = 0.0 if close_thr is None else max((d for d, ov, dist in clusters if ov < 0.05 and dist <= close_thr), default=0.0)
    return (on >= STATIONARY_S or close >= STATIONARY_S), max(on, close)


# ---------------------------------------------------------------- features per segment
def build() -> tuple[list[dict], np.ndarray]:
    rows = list(csv.DictReader(open(DS / "annotations" / "segments.csv")))
    cands = json.loads((WORK / "review" / "candidates.json").read_text())
    scans = {}
    data = []
    for r in rows:
        rec = r["recording"]
        cls = CLASS3.get(r["sublabel"])
        if cls is None:
            continue
        has_tiles = (WORK / "vjepa_tiles" / f"seg_{r['segment_id']}.npz").exists()
        if not (WORK / DET / f"{r['segment_id']}.json").exists() or (not has_tiles and not ALLOW_MISSING):
            continue
        a, b = float(r["event_start_s"]), float(r["event_end_s"])          # recording time
        ca = float(r["clip_start_s"])
        # scanner duration/score for this span (0 if the scan never flagged it)
        over = [c for c in cands if c["recording"] == rec and c["start"] < b and a < c["end"]]
        duration = max((min(b, c["end"]) - max(a, c["start"]) for c in over), default=0.0)
        if r["source"] == "candidate_review":
            duration = b - a
        if rec not in scans:
            d = np.load(WORK / "scan" / f"{rec}.npz")
            scans[rec] = (d["t"], d["dist"].astype(np.float32))
        st, sd = scans[rec]
        sel = (st >= a) & (st <= b)
        _, _, g16, ring16, g32, ring32 = zone(rec)
        vj_zone = persist(sd[sel][:, g16]) if sel.any() else 0.0
        vj_ring = persist(sd[sel][:, ring16]) if sel.any() else 0.0
        hi_zone = hi_ring = 0.0
        if has_tiles:
            tl = np.load(WORK / "vjepa_tiles" / f"seg_{r['segment_id']}.npz")
            tt, td = tl["t"] + ca, tl["dist"].astype(np.float32)           # to recording time
            tsel = (tt >= a) & (tt <= b)
            if tsel.sum() < 1:
                tsel = np.ones(len(tt), bool)
            hi_zone = persist(td[tsel][:, g32]) if len(td) else 0.0
            hi_ring = persist(td[tsel][:, ring32]) if len(td) else 0.0
        geo = track_features(r, rec, a - ca, b - ca)
        cl = stationary_clusters(r, rec, a - ca, b - ca)
        long_ = [c for c in cl if c[0] >= STATIONARY_S]
        geo2 = {"geo2_on_dur": max((c[0] for c in cl if c[1] >= 0.05), default=0.0),
                "geo2_min_dist": min((c[2] for c in long_), default=9.9),
                "geo2_max_overlap": max((c[1] for c in long_), default=0.0),
                "geo2_longest": max((c[0] for c in cl), default=0.0)}
        data.append({**{k: r[k] for k in ("segment_id", "site", "recording", "lighting", "tags", "source", "sublabel")},
                     "cls": cls, "vjepa_score": vj_zone, "duration": duration, "vj_ring": vj_ring,
                     "hi_zone": hi_zone, "hi_ring": hi_ring, **geo, **geo2, "clusters": cl})
    return data


FEATURES = ["vjepa_score", "duration", "vj_ring", "hi_zone", "hi_ring",
            "geo_on_dur", "geo_close_dur", "geo_min_dist", "geo_max_overlap", "geo_n_stationary",
            "geo2_on_dur", "geo2_min_dist", "geo2_max_overlap", "geo2_longest"]
CLOSE_GRID = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]


def grouped_scores(X, y, groups, make):
    """Out-of-group predicted probabilities (each group predicted by a model trained without it)."""
    p = np.full(len(y), np.nan)
    for g in np.unique(groups):
        te = groups == g
        if len(set(y[~te])) < 2:
            continue
        p[te] = make().fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
    return p


def metrics(y, score, pred):
    ok = ~np.isnan(score)
    if ok.sum() == 0:
        return {k: np.nan for k in ("AUC", "recall", "precision", "F1", "bal_acc", "false_alarm_rate")}
    y, score, pred = y[ok], score[ok], pred[ok]
    return {"AUC": roc_auc_score(y, score) if len(set(y)) == 2 else np.nan,
            "recall": recall_score(y, pred, zero_division=0), "precision": precision_score(y, pred, zero_division=0),
            "F1": f1_score(y, pred, zero_division=0), "bal_acc": balanced_accuracy_score(y, pred),
            "false_alarm_rate": float(pred[y == 0].mean()) if (y == 0).any() else np.nan}


def main() -> int:
    data = build()
    cls = np.array([d["cls"] for d in data])
    X = np.array([[d[f] for f in FEATURES] for d in data], np.float32)
    rec = np.array([d["recording"] for d in data]); site = np.array([d["site"] for d in data])
    col = {f: X[:, i] for i, f in enumerate(FEATURES)}
    lines = [f"detections: {DET}", f"segments scored: {len(data)}  (on_track {int((cls == 'on_track').sum())}, too_close "
             f"{int((cls == 'too_close').sum())}, safe {int((cls == 'safe').sum())}); {len(set(rec))} recordings", ""]

    def lr():
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=5000, class_weight="balanced"))

    def gb():
        return HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.05,
                                              class_weight="balanced", random_state=0)

    tasks = {"three-level: ALARM = on track": cls == "on_track",
             "merged: ALARM = on track OR too close": np.isin(cls, ["on_track", "too_close"])}
    summary = {}
    for task, y in tasks.items():
        y = y.astype(int)
        lines += [f"== {task}   (positives {y.sum()}, negatives {(1 - y).sum()})",
                  f"{'method':42s} {'AUC':>5s} {'recall':>7s} {'prec.':>6s} {'F1':>5s} {'bal.acc':>8s} {'FA rate':>8s}"]
        geo_rule = (col["geo_on_dur"] >= STATIONARY_S) if "OR" not in task else \
                   ((col["geo_on_dur"] >= STATIONARY_S) | (col["geo_close_dur"] >= STATIONARY_S))
        geo_score = col["geo_on_dur"] if "OR" not in task else np.maximum(col["geo_on_dur"], col["geo_close_dur"])
        rows = [
            ("V-JEPA score (current, thr 0.30)", col["vjepa_score"], col["vjepa_score"] >= 0.30),
            ("duration flagged (thr 6 s)", col["duration"], col["duration"] >= 6),
            ("high-res V-JEPA zone (thr 0.30)", col["hi_zone"], col["hi_zone"] >= 0.30),
            ("geometry rule (footprint, stationary >= 3 s)", geo_score + 0.01 * col["geo_max_overlap"], geo_rule),
        ]
        merged = "OR" in task
        v2 = [rule_v2(d["clusters"], 0.5 if merged else None) for d in data]
        rows.append(("geometry v2: no track IDs" + (", close <= 0.5" if merged else ""),
                     np.array([s for _, s in v2]), np.array([a for a, _ in v2])))
        if merged:
            # "too close" distance chosen on the OTHER site (no peeking at the test site)
            pred, score, chosen = np.zeros(len(y), bool), np.zeros(len(y)), {}
            for test_site in ("10th", "bicentennial"):
                tr, te = site != test_site, site == test_site
                best = max(CLOSE_GRID, key=lambda thr: f1_score(y[tr], [rule_v2(data[i]["clusters"], thr)[0] for i in np.where(tr)[0]]))
                chosen[test_site] = best
                for i in np.where(te)[0]:
                    pred[i], score[i] = rule_v2(data[i]["clusters"], best)
            rows.append((f"geometry v2, close thr tuned on other site {chosen}", score, pred))
        for gname, groups in (("unseen recording", rec), ("unseen site", site)):
            for mname, make in (("logistic regression", lr), ("gradient boosting", gb)):
                p = grouped_scores(X, y, groups, make)
                rows.append((f"learned: {mname}, {gname}", p, p >= 0.5))
        for name, s, pred in rows:
            m = metrics(y, np.asarray(s, float), np.asarray(pred, bool))
            summary[(task, name)] = m
            lines.append(f"{name:42s} {m['AUC']:5.2f} {m['recall']:7.2f} {m['precision']:6.2f} {m['F1']:5.2f} "
                         f"{m['bal_acc']:8.2f} {m['false_alarm_rate']:8.2f}")
        lines.append("")

    # 3-class version of the three-level policy
    y3 = np.array([{"safe": 0, "too_close": 1, "on_track": 2}[c] for c in cls])
    rule3 = np.where(col["geo_on_dur"] >= STATIONARY_S, 2, np.where(col["geo_close_dur"] >= STATIONARY_S, 1, 0))
    p3 = np.zeros(len(y3), int)
    for g in np.unique(rec):
        te = rec == g
        m = HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.05, class_weight="balanced",
                                           random_state=0).fit(X[~te], y3[~te])
        p3[te] = m.predict(X[te])
    for name, pred in (("geometry rule", rule3), ("gradient boosting, unseen recording", p3)):
        cm = confusion_matrix(y3, pred, labels=[0, 1, 2])
        lines += [f"== three-level as 3 classes: {name}   macro-F1 {f1_score(y3, pred, average='macro'):.2f}",
                  "true \\ pred        safe  too_close  on_track"] + \
                 [f"{lab:12s} {r[0]:10d} {r[1]:10d} {r[2]:9d}" for lab, r in zip(["safe", "too_close", "on_track"], cm)] + [""]

    # where the best learned model fails, by condition (merged policy, unseen recording, boosting)
    y = tasks["merged: ALARM = on track OR too close"].astype(int)
    p = grouped_scores(X, y, rec, gb)
    lines.append("merged policy, gradient boosting (unseen recording), by condition:")
    for tag in ("day", "dusk", "night", "severe_weather", "camera_shake"):
        m = np.array([tag in d["tags"].split(";") or d["lighting"] == tag for d in data])
        if m.sum() >= 3 and len(set(y[m])) == 2:
            mm = metrics(y[m], p[m], p[m] >= 0.5)
            lines.append(f"  {tag:15s} n={m.sum():3d}  AUC {mm['AUC']:.2f}  recall {mm['recall']:.2f}  FA rate {mm['false_alarm_rate']:.2f}")
        elif m.sum():
            lines.append(f"  {tag:15s} n={m.sum():3d}  accuracy {( (p[m] >= 0.5) == y[m]).mean():.2f} (one class only)")
    gbm = gb().fit(X, y)
    from sklearn.inspection import permutation_importance
    imp = permutation_importance(gbm, X, y, scoring="roc_auc", n_repeats=20, random_state=0)
    order = np.argsort(-imp.importances_mean)
    lines.append("\nfeature importance (merged policy, permutation, in-sample): " +
                 ", ".join(f"{FEATURES[i]} {imp.importances_mean[i]:.3f}" for i in order[:6]))

    text = "\n".join(lines)
    print(text)
    (HERE / f"policy_results{SUFFIX}.txt").write_text(text + "\n")
    json.dump(data, open(HERE / f"policy_features{SUFFIX}.json", "w"), indent=1, default=float)

    # figure: geometry feature map
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    colors = {"on_track": "#d9453b", "too_close": "#e8a33d", "safe": "#4c9be8"}
    for c, colr in colors.items():
        m = cls == c
        ax[0].scatter(np.minimum(col["geo_min_dist"][m], 3), col["geo_max_overlap"][m], s=18, c=colr, label=c, alpha=0.8)
        ax[1].scatter(col["hi_zone"][m], col["duration"][m], s=18, c=colr, label=c, alpha=0.8)
    ax[0].set_xlabel("closest stationary footprint to rail band (box heights, capped 3)"); ax[0].set_ylabel("max footprint overlap with rail band")
    ax[1].set_xlabel("high-res V-JEPA zone persistence"); ax[1].set_ylabel("flagged duration (s)")
    ax[0].legend(); fig.tight_layout(); fig.savefig(HERE / f"policy_features{SUFFIX}.png", dpi=110)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
