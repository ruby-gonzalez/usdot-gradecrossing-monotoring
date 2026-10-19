"""Do V-JEPA 2 features separate crossing situations without training a classifier?

Labels per 2 s window (by window centre):
  stopped    vehicle standing/manoeuvring in the danger zone (clip01, clip07, clip08)
  train      train in the crossing
  gates_down gates lowered/moving, no train yet or any more
  normal     gates up, no train (traffic may pass)
Windows within 1 s of a label change are "transition" and left out of the scores.

Checks:
  1. leave-one-clip-out k-NN (cosine, k=5): train on 7 clips, test on the 8th.
     "raw" features, and "per-camera normalised" (subtract that camera's mean
     'normal' feature — a deployed system would know its own camera's normal).
  2. 2-D maps (PCA, t-SNE) coloured by label.
  3. per-clip "distance from this camera's normal" over time (anomaly-style).

    .venv-vjepa/bin/python experiments/vjepa_team_clips/vjepa_analysis.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, confusion_matrix  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402

HERE = Path(__file__).resolve().parent
D = np.load(HERE / "vjepa_features.npz")
CLASSES = ["normal", "gates_down", "train", "stopped"]
COLORS = {"normal": "#4c9be8", "gates_down": "#e8a33d", "train": "#7a7a7a", "stopped": "#d9453b",
          "transition": "#dddddd"}

STOPPED = {"clip01": [(2.0, 28.0)], "clip07": [(2.3, 5.2)], "clip08": [(3.3, 6.0)]}
TRAIN = {"clip01": [(28, 33)], "clip02": [(28, 55)], "clip03": [(34, 71)], "clip04": [(32, 44)],
         "clip05": [(30, 82)], "clip06": [(60, 89)], "clip07": [(5.2, 8)], "clip08": [(6.0, 9)]}
GATES = {"clip02": [(8, 66)], "clip03": [(8, 88)], "clip04": [(6, 52)], "clip05": [(6, 97)], "clip06": [(10, 110)]}


def label_at(clip: str, t: float) -> str:
    def inside(spans, pad=0.0):
        return any(a - pad <= t <= b + pad for a, b in spans.get(clip, []))
    lab = ("stopped" if inside(STOPPED) else "train" if inside(TRAIN)
           else "gates_down" if inside(GATES) else "normal")
    # near a boundary of any span -> ambiguous
    edges = [e for spans in (STOPPED, TRAIN, GATES) for a, b in spans.get(clip, []) for e in (a, b)]
    if any(abs(t - e) < 1.0 for e in edges):
        return "transition"
    return lab


clips = D["clip"]
times = D["t"]
labels = np.array([label_at(c, t) for c, t in zip(clips, times)])
keep = labels != "transition"


def l2(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def camera_normalised(x):
    out = x.copy()
    for c in np.unique(clips):
        m = clips == c
        ref = m & (labels == "normal")
        if ref.sum() == 0:                      # no clean 'normal' window: use the first window
            ref = m & (times == times[m].min())
        out[m] = x[m] - x[ref].mean(axis=0)
    return out


def loco(x):
    """Leave-one-clip-out kNN; returns balanced accuracy, confusion, per-clip accuracy."""
    x = l2(x)
    y_true, y_pred = [], []
    for c in np.unique(clips):
        test = (clips == c) & keep
        train = (clips != c) & keep
        if test.sum() == 0:
            continue
        knn = KNeighborsClassifier(n_neighbors=5, metric="cosine").fit(x[train], labels[train])
        y_true += list(labels[test])
        y_pred += list(knn.predict(x[test]))
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    return balanced_accuracy_score(y_true, y_pred), cm


def fmt_cm(cm):
    head = "true \\ pred " + "".join(f"{c[:10]:>11}" for c in CLASSES)
    rows = [head] + [f"{c:<12}" + "".join(f"{v:>11d}" for v in r) + f"   recall {r[i] / max(1, r.sum()):.2f}"
                     for i, (c, r) in enumerate(zip(CLASSES, cm))]
    return "\n".join(rows)


def main():
    n = {c: int(((labels == c) & keep).sum()) for c in CLASSES}
    print(f"windows: {len(labels)}  scored: {int(keep.sum())}  per class: {n}\n")
    feats = {"V-JEPA zone": D["zone"], "V-JEPA global": D["glob"], "baseline (pixels/motion)": D["base"]}
    results = {}
    for name, x in feats.items():
        for norm in ("raw", "per-camera normalised"):
            xx = camera_normalised(x) if norm != "raw" else x
            if name.startswith("baseline"):
                xx = (xx - xx.mean(0)) / (xx.std(0) + 1e-6)
            acc, cm = loco(xx)
            results[(name, norm)] = acc
            print(f"== {name}, {norm}: balanced accuracy {acc:.2f} (chance 0.25)")
            print(fmt_cm(cm), "\n")

    # 2-D maps for the zone features
    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    for row, norm in enumerate(("raw", "per-camera normalised")):
        x = l2(camera_normalised(D["zone"]) if norm != "raw" else D["zone"])
        for col, (proj, title) in enumerate([(PCA(2).fit_transform(x), "PCA"),
                                             (TSNE(2, perplexity=25, init="pca", random_state=0).fit_transform(x), "t-SNE")]):
            ax = axes[row, col]
            for lab in ["transition"] + CLASSES:
                m = labels == lab
                ax.scatter(proj[m, 0], proj[m, 1], s=14 if lab != "stopped" else 30, c=COLORS[lab],
                           label=lab, alpha=0.85, edgecolors="none")
            for c in np.unique(clips):
                m = clips == c
                cx, cy = proj[m].mean(0)
                ax.annotate(c.replace("clip", "c"), (cx, cy), fontsize=8, alpha=0.6)
            ax.set_title(f"V-JEPA zone features, {norm} — {title}")
            ax.set_xticks([]); ax.set_yticks([])
    axes[0, 0].legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "vjepa_map.png", dpi=110)

    # distance from each camera's normal over time
    x = l2(D["zone"])
    fig, axes = plt.subplots(4, 2, figsize=(13, 11), sharey=True)
    for ax, c in zip(axes.ravel(), sorted(np.unique(clips))):
        m = clips == c
        ref = m & (labels == "normal")
        if ref.sum() == 0:
            ref = m & (times == times[m].min())
        r = l2(x[ref].mean(0, keepdims=True))[0]
        dist = 1 - x[m] @ r
        for lab in CLASSES:
            for t, l in zip(times[m], labels[m]):
                if l == lab:
                    ax.axvspan(t - 0.5, t + 0.5, color=COLORS[lab], alpha=0.25, lw=0)
        ax.plot(times[m], dist, "k.-", lw=1, ms=3)
        ax.set_title(c, fontsize=9)
    axes[0, 0].set_ylabel("cosine distance\nfrom camera's normal")
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[l], alpha=0.4) for l in CLASSES]
    fig.legend(handles, CLASSES, loc="upper center", ncol=4)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(HERE / "vjepa_distance.png", dpi=110)
    print("saved vjepa_map.png, vjepa_distance.png")


if __name__ == "__main__":
    main()
