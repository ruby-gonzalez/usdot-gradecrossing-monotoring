"""E29: V-JEPA 2 (and ResNet-18) with a labelled "normal", instead of the median of 40 moments of the same video.

Per-second classes (window centre matched to the nearest labelled second):
  clear     Track 2 truth (data/occupancy_gt/truth_v1.json) says clear
  traffic   inside a v3 segment labelled safe (moving / cross road / behind the stop line), area occupied
  close     inside a v3 segment labelled too close (near_foul_zone, near_exit_side)
  on        inside a v3 segment labelled on the tracks
  (occupied seconds outside any labelled segment, and seconds in both a safe and an alarm-worthy segment, are left out)

1  LOOK      distance of every second to a normal view, per class. Normal views (per patch, cosine, median):
               old     40 evenly spaced windows of the same recording (what E5/E8 did)
               clear   clear seconds of OTHER recordings of the same camera setup (deployable)
             second score = max over area patches (rail zone + too-close areas)
2  DETECTOR  the clear-reference distance held for 3 windows (min over 3, max over patches) as a Track 1 alarm;
             threshold set on one crossing (keep 90% of its alarm-worthy segments), applied to the other
3a BANK      nearest-neighbour distance to a bank of clear + traffic seconds of other recordings, same position
3b CLASSIFIER logistic regression on pooled patch features (mean + max over area patches, and the clear distance),
             leave-one-recording-out; danger (on/close) vs safe (clear/traffic), and 4 classes
Both backbones are run the same way.

    .venv-vjepa/bin/python experiments/vjepa_normal/analyze.py
Writes experiments/vjepa_normal/e29_results.md and docs/lab_meeting/figs/e29_*.png
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.argv_saved = list(sys.argv); sys.argv = [sys.argv[0]]
sys.path.insert(0, str(ROOT / "experiments" / "railwayvids" / "geometry"))
import error_audit as A  # noqa: E402
import fix1_footprint as F1  # noqa: E402

FE = ROOT / "data" / "vjepa_normal" / "feats"
V3 = ROOT / "data" / "railway_crossing_stops_v3"
HOURS = 226.2 / 60
CLASSES = ("clear", "traffic", "close", "on")
RNG = np.random.default_rng(0)
N_REF_PER_REC = 120          # clear (or normal) seconds sampled per other recording for a reference / bank


def cls_of(sub):
    return "on" if sub in A.ON else "close" if sub in A.CLOSE_SUB else "safe" if sub in A.SAFE else None


def unit(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-6)


def load():
    truth = json.loads((ROOT / "data" / "occupancy_gt" / "truth_v1.json").read_text())
    segs = defaultdict(list)
    for s in csv.DictReader(open(V3 / "annotations" / "segments.csv")):
        segs[s["recording"]].append((float(s["event_start_s"]), float(s["event_end_s"]), cls_of(s["sublabel"])))
    recs = sorted(p.stem for p in FE.glob("*.npz"))
    setup = {r: json.loads((A.WORK / "zones" / f"{r}.json").read_text())["setup"] for r in recs}
    data = {}
    for r in recs:
        d = np.load(FE / f"{r}.npz")
        t = d["t"].astype(np.float64)
        tt = np.array(truth[r]["t"], float); occ = truth[r]["occ"]
        lab = []
        for x in t:
            i = int(np.argmin(np.abs(tt - x)))
            o = occ[i] if abs(tt[i] - x) <= 0.6 else None
            inside = {c for a, b, c in segs[r] if a <= x <= b and c}
            if inside & {"on", "close"} and "safe" in inside:
                lab.append(None)
            elif "on" in inside:
                lab.append("on")
            elif "close" in inside:
                lab.append("close")
            elif o == 0:
                lab.append("clear")
            elif "safe" in inside and o == 1:
                lab.append("traffic")
            else:
                lab.append(None)
        pos = list(zip(d["rows"].tolist(), d["cols"].tolist()))
        data[r] = {"t": t, "lab": np.array(lab, object), "pos": pos, "rail": d["rail_frac"],
                   "vjepa": unit(d["vjepa"].astype(np.float32)), "resnet": unit(d["resnet"].astype(np.float32)),
                   "setup": setup[r], "site": r.split("_")[0]}
    return data, segs, recs


def ref_old(D, m):
    f = D[m]; idx = np.linspace(0, len(f) - 1, 40).round().astype(int)
    return {p: v for p, v in zip(D["pos"], unit(np.median(f[idx], axis=0)))}


def pooled(data, r, m, classes, n=N_REF_PER_REC):
    """{position: (N, C) features} of seconds with a class in `classes`, from the other recordings of r's setup."""
    out = defaultdict(list)
    for o, D in data.items():
        if o == r or D["setup"] != data[r]["setup"]:
            continue
        idx = np.where(np.isin(D["lab"], classes))[0]
        if len(idx) > n:
            idx = RNG.choice(idx, n, replace=False)
        for j, p in enumerate(D["pos"]):
            out[p].append(D[m][idx, j])
    return {p: np.concatenate(v) for p, v in out.items() if sum(len(x) for x in v)}


def dist_to(D, m, ref):
    """(W, P) cosine distance to a per-position reference vector; NaN where the position has no reference."""
    f = D[m]; out = np.full(f.shape[:2], np.nan, np.float32)
    for j, p in enumerate(D["pos"]):
        if p in ref:
            out[:, j] = 1 - f[:, j] @ ref[p]
    return out


def bank_dist(D, m, bank):
    import torch
    f = D[m]; out = np.full(f.shape[:2], np.nan, np.float32)
    for j, p in enumerate(D["pos"]):
        if p in bank:
            s = torch.from_numpy(f[:, j]) @ torch.from_numpy(bank[p]).T
            out[:, j] = 1 - s.max(1).values.numpy()
    return out


def persist(d, k=3):
    run = np.stack([np.nanmin(d[i:i + k], axis=0) for i in range(len(d) - k + 1)])
    s = np.nanmax(run, axis=1)
    return np.concatenate([s, np.full(k - 1, s[-1] if len(s) else 0)])


def auc(pos, neg):
    from sklearn.metrics import roc_auc_score
    pos, neg = np.asarray(pos), np.asarray(neg)
    pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    if not len(pos) or not len(neg):
        return np.nan
    return roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])


def alarms_from(t, flag):
    out, s = [], None
    for x, f in zip(t, flag):
        if f and s is None:
            s = x
        if not f and s is not None:
            out.append((s, x)); s = None
    if s is not None:
        out.append((s, t[-1]))
    return A.merge(out)


def track1(data, segs, recs, score, thr):
    segl = [{"recording": r, "cls": c, "start": a, "end": b} for r in recs for a, b, c in segs[r]]
    al = {r: alarms_from(data[r]["t"], score[r] >= thr) for r in recs}
    return F1.score(al, segl, recs, "merged", HOURS * len(recs) / 23)


def cross_site(data, segs, recs, score):
    """Threshold keeping 90% of one crossing's alarm-worthy segments, applied to the other."""
    res = {}
    for tune, test in (("10th", "bicentennial"), ("bicentennial", "10th")):
        rt = [r for r in recs if data[r]["site"] == tune]; rs = [r for r in recs if data[r]["site"] == test]
        peaks = []
        for r in rt:
            for a, b, c in segs[r]:
                if c in ("on", "close"):
                    sel = (data[r]["t"] >= a) & (data[r]["t"] <= b)
                    if sel.any():
                        peaks.append(np.nanmax(score[r][sel]))
        thr = float(np.quantile(peaks, 0.10))
        res[test] = (thr, track1(data, segs, rs, score, thr))
    return res


def main() -> int:
    data, segs, recs = load()
    print(len(recs), "recordings;", {c: int(sum((D["lab"] == c).sum() for D in data.values())) for c in CLASSES})
    L = ["# E29: V-JEPA with a labelled normal (and ResNet-18 the same way)", "",
         f"{len(recs)} recordings. Labelled seconds: " +
         ", ".join(f"{c} {int(sum((D['lab'] == c).sum() for D in data.values()))}" for c in CLASSES) +
         ". Area = rail zone + too-close areas (zones drawn by hand).", ""]
    scores = {}
    for m in ("vjepa", "resnet"):
        name = {"vjepa": "V-JEPA 2", "resnet": "ResNet-18"}[m]
        per = {k: {} for k in ("old", "clear", "bank")}
        for r in recs:
            D = data[r]
            per["old"][r] = dist_to(D, m, ref_old(D, m))
            cref = {p: unit(np.median(v, axis=0)) for p, v in pooled(data, r, m, ["clear"]).items()}
            per["clear"][r] = dist_to(D, m, cref)
            per["bank"][r] = bank_dist(D, m, pooled(data, r, m, ["clear", "traffic"], n=200))
        scores[m] = per
        # ---- 1 LOOK
        L += [f"## {name}", "", "### 1. Distance to normal, per class (max over area patches; median [25th–75th percentile])", "",
              "| Normal view | clear | normal traffic | too close | on the tracks | AUC danger vs traffic | AUC danger vs clear | AUC traffic vs clear |",
              "|---|---|---|---|---|---|---|---|"]
        for k, label in (("old", "old: 40 moments of the same video"), ("clear", "clear seconds, other recordings"),
                         ("bank", "nearest of clear + traffic seconds, other recordings")):
            v = {c: np.concatenate([np.nanmax(per[k][r], axis=1)[data[r]["lab"] == c] for r in recs]) for c in CLASSES}
            q = lambda x: f"{np.nanmedian(x):.3f} [{np.nanpercentile(x, 25):.3f}–{np.nanpercentile(x, 75):.3f}]"
            dang = np.r_[v["close"], v["on"]]
            L.append(f"| {label} | {q(v['clear'])} | {q(v['traffic'])} | {q(v['close'])} | {q(v['on'])} | "
                     f"{auc(dang, v['traffic']):.2f} | {auc(dang, v['clear']):.2f} | {auc(v['traffic'], v['clear']):.2f} |")
            scores[m][k + "_sec"] = v
        # ---- 2 DETECTOR (persistence on the clear reference and on the bank)
        L += ["", "### 2. As a Track 1 detector (held for 3 windows; threshold set on one crossing, tested on the other)", "",
              "| Normal view | Tested on | Threshold | Recall (alarm-worthy segments) | False alarms / h |", "|---|---|---|---|---|"]
        for k in ("old", "clear", "bank"):
            ps = {r: persist(per[k][r]) for r in recs}
            for test, (thr, s) in cross_site(data, segs, recs, ps).items():
                L.append(f"| {k} | {test} | {thr:.3f} | {s['recall']:.2f} ({s['caught']}/{s['n']}) | {s['false_h']:.1f} |")
        # ---- 3b CLASSIFIER
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import f1_score
        X, Y, G = [], [], []
        feats = {}
        for r in recs:
            D = data[r]; f = D[m]; dc = per["clear"][r]
            x = np.concatenate([f.mean(1), f.max(1), np.c_[np.nanmax(dc, 1), np.nanmean(dc, 1)]], axis=1)
            x = np.nan_to_num(x); feats[r] = x
            keep = np.isin(D["lab"], CLASSES)
            X.append(x[keep]); Y.append(D["lab"][keep]); G += [r] * int(keep.sum())
        X, Y, G = np.concatenate(X), np.concatenate(Y).astype(str), np.array(G)
        prob = {}; pred4 = np.empty(len(Y), object)
        for r in recs:
            tr, te = G != r, G == r
            yb = np.isin(Y[tr], ["close", "on"]).astype(int)
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            clf = LogisticRegression(C=0.05, max_iter=2000, class_weight="balanced").fit((X[tr] - mu) / sd, yb)
            prob[r] = clf.predict_proba((feats[r] - mu) / sd)[:, 1]
            if te.any():
                c4 = LogisticRegression(C=0.05, max_iter=2000, class_weight="balanced").fit((X[tr] - mu) / sd, Y[tr])
                pred4[te] = c4.predict((X[te] - mu) / sd)
        pb = np.concatenate([prob[r][np.isin(data[r]["lab"], CLASSES)] for r in recs])
        yb = np.isin(Y, ["close", "on"])
        L += ["", "### 3b. Classifier on the features (leave-one-recording-out)", "",
              f"- Danger vs safe, per second: AUC **{auc(pb[yb], pb[~yb]):.2f}**; danger vs normal traffic "
              f"{auc(pb[yb], pb[Y == 'traffic']):.2f}; danger vs clear {auc(pb[yb], pb[Y == 'clear']):.2f}.",
              f"- Four classes (clear / traffic / too close / on the tracks): macro-F1 {f1_score(Y, pred4.astype(str), average='macro'):.2f}, "
              f"accuracy {np.mean(Y == pred4.astype(str)):.2f}."]
        cm = {(a, b): int(((Y == a) & (pred4.astype(str) == b)).sum()) for a in CLASSES for b in CLASSES}
        L += ["", "| true \\ predicted | " + " | ".join(CLASSES) + " |", "|---|---|---|---|---|"]
        L += [f"| {a} | " + " | ".join(str(cm[(a, b)]) for b in CLASSES) + " |" for a in CLASSES]
        ps = {r: persist(prob[r][:, None]) for r in recs}
        L += ["", "| Classifier probability held 3 s, threshold 0.5 | Recall | False alarms / h |", "|---|---|---|"]
        for site in ("10th", "bicentennial"):
            rs = [r for r in recs if data[r]["site"] == site]
            s = track1(data, segs, rs, ps, 0.5)
            L.append(f"| {site} | {s['recall']:.2f} ({s['caught']}/{s['n']}) | {s['false_h']:.1f} |")
        s = track1(data, segs, recs, ps, 0.5)
        L.append(f"| all | {s['recall']:.2f} ({s['caught']}/{s['n']}) | {s['false_h']:.1f} |")
        scores[m]["clf"] = (pb, Y)
        L.append("")
    L += ["Reference on the same labels: YOLO + geometry (E8 rule, v3 labels) recall 0.91 at 2.1 false alarms/h.", ""]
    text = "\n".join(L)
    print(text)
    (HERE / "e29_results.md").write_text(text + "\n")
    plot(scores)
    return 0


def plot(scores):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"clear": "#8a94a6", "traffic": "#3d6e9e", "close": "#e07a1f", "on": "#c0392b"}
    lab = {"clear": "clear", "traffic": "normal traffic", "close": "too close", "on": "on the tracks"}
    fig, axs = plt.subplots(2, 3, figsize=(15, 7.5), sharey="row")
    for i, m in enumerate(("vjepa", "resnet")):
        for j, (k, title) in enumerate((("old", "old normal: 40 moments, same video"), ("clear", "normal = clear seconds (other recordings)"),
                                         ("bank", "normal = nearest clear / traffic second"))):
            ax = axs[i, j]; v = scores[m][k + "_sec"]
            data = [v[c][~np.isnan(v[c])] for c in CLASSES]
            bp = ax.boxplot(data, patch_artist=True, showfliers=False, widths=0.6)
            for b, c in zip(bp["boxes"], CLASSES):
                b.set_facecolor(col[c]); b.set_alpha(0.85)
            ax.set_xticks(range(1, 5)); ax.set_xticklabels([lab[c] for c in CLASSES], fontsize=9.5)
            ax.set_title(f"{'V-JEPA 2' if m == 'vjepa' else 'ResNet-18'}: {title}", fontsize=11, loc="left")
            ax.spines[["top", "right"]].set_visible(False)
        axs[i, 0].set_ylabel("distance from normal\n(max over area patches)")
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "lab_meeting" / "figs" / "e29_distances.png", dpi=180, facecolor="white")
    print("wrote e29_distances.png")


if __name__ == "__main__":
    raise SystemExit(main())
