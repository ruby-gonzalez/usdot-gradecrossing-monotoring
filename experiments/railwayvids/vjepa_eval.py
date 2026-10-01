"""Evaluate V-JEPA 2 features for "vehicle stopped on the tracks (>3 s)" vs "normal".

Unsupervised (no training):
  any       max over windows and zone patches of the distance to the recording's reference
  persist   max over zone patches of the distance that held for 3 consecutive windows
            (~3 s): the feature-space version of the dwell rule
  Same two scores from raw pixels (per-cell colour difference to the median background)
  as a no-deep-learning baseline.

Supervised (logistic regression on frozen features):
  raw zone embedding, camera-normalised zone embedding (minus the recording's
  reference), and the 4 distance statistics. Splits: train on one site / test on the
  other, and leave-one-recording-out.

    .venv-vjepa/bin/python experiments/railwayvids/vjepa_eval.py
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, roc_auc_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "data" / "railwayvids_work"
CACHE = WORK / "vjepa"
HERE = Path(__file__).resolve().parent
GRID, SIZE, PERSIST = 16, 256, 3
RNG = np.random.default_rng(0)


def zone_grid(rec: str) -> np.ndarray:
    poly = np.asarray(json.loads((WORK / "zones" / f"{rec}.json").read_text())["vertices"], np.float32)
    mask = np.zeros((720, 1280), np.uint8)
    cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 255)
    small = cv2.resize(mask, (SIZE, SIZE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    frac = small.reshape(GRID, SIZE // GRID, GRID, SIZE // GRID).mean(axis=(1, 3))
    return frac >= 0.3


def persist_score(d: np.ndarray, k: int = PERSIST) -> float:
    """d: (windows, cells). Max over cells of the k-window running minimum."""
    if len(d) < k:
        return float(d.min(axis=0).max())
    run = np.stack([d[i:i + k].min(axis=0) for i in range(len(d) - k + 1)])
    return float(run.max())


def pixel_distances(c: dict, times: np.ndarray, zone: np.ndarray) -> np.ndarray:
    ref = cv2.resize(cv2.imread(str(WORK / "refs" / f"{c['recording']}.png")), (SIZE, SIZE),
                     interpolation=cv2.INTER_AREA).astype(np.float32)
    cap = cv2.VideoCapture(str(ROOT / "data" / "railwayvids" / c["clip"]))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, f = cap.read()
        f = cv2.resize(f, (SIZE, SIZE), interpolation=cv2.INTER_AREA).astype(np.float32)
        cell = np.abs(f - ref).mean(axis=2).reshape(GRID, SIZE // GRID, GRID, SIZE // GRID).mean(axis=(1, 3)) / 255
        out.append(cell[zone])
    return np.stack(out)


def cosine_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-6)
    b = b / (np.linalg.norm(b, axis=-1, keepdims=True) + 1e-6)
    return 1 - (a * b).sum(-1)


def auc_ci(y, s, n=2000):
    y, s = np.asarray(y), np.asarray(s)
    vals = []
    for _ in range(n):
        i = RNG.integers(0, len(y), len(y))
        if len(set(y[i])) == 2:
            vals.append(roc_auc_score(y[i], s[i]))
    return roc_auc_score(y, s), np.percentile(vals, 2.5), np.percentile(vals, 97.5)


def transfer_threshold(y, s, site):
    """Pick the threshold that maximises balanced accuracy on one site, apply to the other."""
    res = []
    for train_site in ("10th", "bicentennial"):
        tr, te = site == train_site, site != train_site
        cands = np.unique(s[tr])
        best = max(cands, key=lambda th: balanced_accuracy_score(y[tr], s[tr] >= th))
        res.append(balanced_accuracy_score(y[te], s[te] >= best))
    return res


def main() -> int:
    clips = json.loads((CACHE / "clips.json").read_text())
    y = np.array([c["label"] for c in clips]); site = np.array([c["site"] for c in clips])
    rec = np.array([c["recording"] for c in clips])
    feats = {"raw": [], "norm": [], "stats": []}
    scores = {"V-JEPA any": [], "V-JEPA persist": [], "pixels any": [], "pixels persist": []}
    per_clip_series = {}
    for c in clips:
        tok = np.load(CACHE / f"clip_{c['id']}.npy").astype(np.float32)          # (W,16,16,1024)
        times = np.load(CACHE / f"clip_{c['id']}_t.npy")
        ref = np.load(CACHE / f"ref_{c['recording']}.npy").astype(np.float32)    # (16,16,1024)
        z = zone_grid(c["recording"])
        d = cosine_dist(tok[:, z], ref[z][None])                                  # (W, zone cells)
        pd = pixel_distances(c, times, z)
        scores["V-JEPA any"].append(float(d.max())); scores["V-JEPA persist"].append(persist_score(d))
        scores["pixels any"].append(float(pd.max())); scores["pixels persist"].append(persist_score(pd))
        zm = tok[:, z].mean(axis=1)
        feats["raw"].append(zm.mean(0)); feats["norm"].append((zm - ref[z].mean(0)).mean(0))
        feats["stats"].append([d.max(), np.percentile(d, 90), d.mean(), persist_score(d)])
        per_clip_series[c["id"]] = (times, d.max(axis=1))
    for k in feats:
        feats[k] = np.asarray(feats[k], np.float32)
    s_arr = {k: np.asarray(v) for k, v in scores.items()}

    lines = [f"clips: {len(y)} (on-tracks {y.sum()}, normal {len(y) - y.sum()}); "
             f"10th {int((site == '10th').sum())}, bicentennial {int((site == 'bicentennial').sum())}; "
             f"{len(set(rec))} recordings", "", "Unsupervised scores (no training)",
             f"{'score':16s} {'AUC all [95% CI]':>24s} {'AUC 10th':>9s} {'AUC bic':>8s} {'bal.acc thr 10th->bic':>22s} {'bic->10th':>10s}"]
    for name, s in s_arr.items():
        a, lo, hi = auc_ci(y, s)
        a10 = roc_auc_score(y[site == "10th"], s[site == "10th"])
        ab = roc_auc_score(y[site == "bicentennial"], s[site == "bicentennial"])
        t1, t2 = transfer_threshold(y, s, site)
        lines.append(f"{name:16s} {a:9.2f} [{lo:.2f}-{hi:.2f}]      {a10:9.2f} {ab:8.2f} {t1:22.2f} {t2:10.2f}")

    # occupancy monitor results (if run)
    for tag in ("nodet", "det"):
        p = HERE / f"occupancy_{tag}.json"
        if p.exists():
            occ = {r["id"]: r for r in json.loads(p.read_text())}
            s = np.array([occ[c["id"]]["score"] for c in clips]); pred = np.array([occ[c["id"]]["alarm"] for c in clips])
            a, lo, hi = auc_ci(y, s)
            a10 = roc_auc_score(y[site == "10th"], s[site == "10th"]); ab = roc_auc_score(y[site == "bicentennial"], s[site == "bicentennial"])
            lines.append(f"{'occupancy ' + tag:16s} {a:9.2f} [{lo:.2f}-{hi:.2f}]      {a10:9.2f} {ab:8.2f}   "
                         f"alarm@3s: recall {pred[y == 1].mean():.2f}, false-alarm rate {pred[y == 0].mean():.2f}, "
                         f"bal.acc {balanced_accuracy_score(y, pred):.2f}")

    lines += ["", "Supervised probe (logistic regression on frozen features)",
              f"{'features':22s} {'10th->bic AUC':>14s} {'bic->10th AUC':>14s} {'leave-1-rec-out AUC':>20s} {'LORO bal.acc':>13s}"]
    for name, X in [("V-JEPA zone raw", feats["raw"]), ("V-JEPA zone cam-norm", feats["norm"]),
                    ("V-JEPA dist stats", feats["stats"])]:
        def model():
            return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=5000, class_weight="balanced"))
        cross = []
        for tr_site in ("10th", "bicentennial"):
            tr, te = site == tr_site, site != tr_site
            m = model().fit(X[tr], y[tr]); cross.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
        prob = np.zeros(len(y))
        for r in np.unique(rec):
            te = rec == r
            if len(set(y[~te])) < 2:
                continue
            prob[te] = model().fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
        lines.append(f"{name:22s} {cross[0]:14.2f} {cross[1]:14.2f} {roc_auc_score(y, prob):20.2f} "
                     f"{balanced_accuracy_score(y, prob >= 0.5):13.2f}")
    text = "\n".join(lines)
    print(text)
    (HERE / "vjepa_eval_results.txt").write_text(text + "\n")

    # figure: score distributions
    fig, axes = plt.subplots(1, len(s_arr) + 1, figsize=(16, 4))
    allsets = dict(s_arr)
    p = HERE / "occupancy_nodet.json"
    if p.exists():
        occ = {r["id"]: r for r in json.loads(p.read_text())}
        allsets["occupancy dwell (s)"] = np.array([occ[c["id"]]["score"] for c in clips])
    for ax, (name, s) in zip(axes, allsets.items()):
        for k, (lab, col) in enumerate([(0, "#4c9be8"), (1, "#d9453b")]):
            for st, mk in (("10th", "o"), ("bicentennial", "^")):
                m = (y == lab) & (site == st)
                ax.scatter(np.full(m.sum(), k) + RNG.uniform(-0.15, 0.15, m.sum()), s[m], c=col, marker=mk, s=22, alpha=0.8)
        ax.set_xticks([0, 1], ["normal", "on tracks"]); ax.set_title(name, fontsize=9)
    axes[0].legend(handles=[plt.Line2D([], [], marker="o", ls="", c="k", label="10th"),
                            plt.Line2D([], [], marker="^", ls="", c="k", label="bicentennial")], fontsize=8)
    fig.tight_layout(); fig.savefig(HERE / "vjepa_eval_scores.png", dpi=110)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
