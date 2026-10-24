"""E32: which classifier on V-JEPA 2 features best separates danger from safe seconds? (ResNet-18 for comparison)

Task (as E29, but on dataset v4): every second (V-JEPA window) labelled clear / normal traffic / too close / on the tracks
(v4 clips + Track 2 truth, see analyze.py); danger = too close or on the tracks. Each recording is predicted by a model
trained on the other 22 (leave-one-recording-out); a second split trains on one crossing and tests on the other.

Inputs per second:
  pooled    mean and max over the area patches of the unit patch features, + the clear-normal distance (E29 cache)
  temporal  pooled features of the second and the two before it, stacked
  patches   every area patch (feature + row, column, share of rail) for the attentive probe
Classifiers: logistic regression (E29's), linear SVM, k-nearest neighbours (PCA-128, cosine), random forest,
gradient boosting (PCA-256), MLP, logistic regression on temporal input, attentive probe (one learned query attending
over the patches, as in the V-JEPA papers).
Scored: per-second AUC (danger vs safe / vs normal traffic / vs clear); as an alarm (score >= threshold held 3 s;
threshold 0.5 for probabilities, 0 for the SVM); as the CHECK queue (stretches without a YOLO + geometry alarm):
real events added beyond YOLO, items per hour, share real.

    .venv-vjepa/bin/python experiments/vjepa_normal/classifiers.py [vjepa | resnet]
Each backbone runs in its own process (gradient boosting hung in OpenMP after the attentive probe had loaded PyTorch in
the same process); parts go to data/vjepa_normal/logs/classifiers_<backbone>.md and are joined into
experiments/vjepa_normal/classifiers_results.md (the "What it shows" section there is written by hand: keep it).
"""

from __future__ import annotations

import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.argv_saved = list(sys.argv)
sys.path.insert(0, str(HERE))
import analyze as Z  # noqa: E402

A, F1 = Z.A, Z.F1
ROOT = Z.ROOT
DS = ROOT / "data" / "railway_crossing_stops_v4"
SC = ROOT / "data" / "vjepa_normal" / "scores"
CLASSES = Z.CLASSES
PART = ROOT / "data" / "vjepa_normal" / "logs"


def load(model):
    """Per recording: t, labels, pooled features (all seconds), patch features (labelled seconds)."""
    truth = json.loads((ROOT / "data" / "occupancy_gt" / "truth_v1.json").read_text())
    segs = defaultdict(list)
    for s in csv.DictReader(open(DS / "annotations" / "segments.csv")):
        segs[s["recording"]].append((float(s["event_start_s"]), float(s["event_end_s"]), Z.cls_of(s["sublabel"])))
    recs = sorted(p.stem for p in Z.FE.glob("*.npz"))
    data = {}
    for r in recs:
        d = np.load(Z.FE / f"{r}.npz")
        t = d["t"].astype(np.float64)
        tt = np.array(truth[r]["t"], float); occ = truth[r]["occ"]
        lab = []
        for x in t:
            i = int(np.argmin(np.abs(tt - x)))
            o = occ[i] if abs(tt[i] - x) <= 0.6 else None
            inside = {c for a, b, c in segs[r] if a <= x <= b and c}
            lab.append(None if inside & {"on", "close"} and "safe" in inside else "on" if "on" in inside else
                       "close" if "close" in inside else "clear" if o == 0 else
                       "traffic" if "safe" in inside and o == 1 else None)
        lab = np.array(lab, object)
        f = Z.unit(d[model].astype(np.float32))
        clear = np.nan_to_num(np.load(SC / f"{r}.npz")[f"clear_{model}"].astype(np.float32))
        pooled = np.concatenate([f.mean(1), f.max(1), clear[:, None]], axis=1)
        extra = np.stack([d["rows"] / 15.0, d["cols"] / 15.0, d["rail_frac"]], 1).astype(np.float32)
        keep = np.isin(lab, CLASSES)
        data[r] = {"t": t, "lab": lab, "pooled": pooled, "site": r.split("_")[0], "extra": extra,
                   "patch_lab": f[keep].astype(np.float16), "keep": keep}
    return data, segs, recs


# ------------------------------------------------------------------ classifiers on pooled / temporal features
def make(name):
    from sklearn.decomposition import PCA
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import Normalizer, StandardScaler
    from sklearn.svm import LinearSVC
    return {
        "logistic regression (E29)": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced")),
        "linear SVM": lambda: make_pipeline(StandardScaler(), LinearSVC(C=0.005, class_weight="balanced", max_iter=5000)),
        "k-nearest neighbours": lambda: make_pipeline(StandardScaler(), PCA(128, random_state=0), Normalizer(),
                                                      KNeighborsClassifier(25, weights="distance")),
        "random forest": lambda: RandomForestClassifier(400, max_features="sqrt", min_samples_leaf=5,
                                                        class_weight="balanced_subsample", n_jobs=-1, random_state=0),
        "gradient boosting": lambda: make_pipeline(StandardScaler(), PCA(256, random_state=0),
                                                   HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                                                  class_weight="balanced", random_state=0)),
        "MLP": lambda: make_pipeline(StandardScaler(), MLPClassifier((256,), alpha=1e-2, early_stopping=True,
                                                                     max_iter=300, random_state=0)),
        "logistic regression, 3 s of context": lambda: make_pipeline(StandardScaler(),
                                                                     LogisticRegression(C=0.02, max_iter=3000, class_weight="balanced")),
    }[name]()


def temporal(x):
    prev1 = np.vstack([x[:1], x[:-1]]); prev2 = np.vstack([x[:2], x[:-2]]) if len(x) > 2 else prev1
    return np.concatenate([prev2, prev1, x], axis=1)


def score_of(clf, X):
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)[:, 1]
    return clf.decision_function(X)


# ------------------------------------------------------------------ attentive probe
class Probe:
    def __init__(self, dim, extra=3, hidden=256, heads=4):
        import torch
        import torch.nn as nn
        self.torch = torch
        self.dev = "mps" if torch.backends.mps.is_available() else "cpu"

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.inp = nn.Sequential(nn.Linear(dim + extra, hidden), nn.GELU(), nn.LayerNorm(hidden))
                self.q = nn.Parameter(torch.randn(1, 1, hidden) * 0.02)
                self.att = nn.MultiheadAttention(hidden, heads, batch_first=True)
                self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 64), nn.GELU(), nn.Linear(64, 1))

            def forward(self, x, pad):
                h = self.inp(x)
                o, _ = self.att(self.q.expand(len(h), -1, -1), h, h, key_padding_mask=pad)
                return self.head(o[:, 0]).squeeze(-1)
        torch.manual_seed(0)
        self.net = Net().to(self.dev)

    @staticmethod
    def batchify(feats, extras):
        """lists of (P_i, D) features and (P_i, 3) extras -> padded array, padding mask"""
        P = max(len(f) for f in feats); D = feats[0].shape[1] + 3
        X = np.zeros((len(feats), P, D), feats[0].dtype); pad = np.ones((len(feats), P), bool)
        for i, (f, e) in enumerate(zip(feats, extras)):
            X[i, :len(f), :-3] = f; X[i, :len(f), -3:] = e; pad[i, :len(f)] = False
        return X, pad

    def fit(self, X, pad, y, idx, epochs=12, bs=256):
        """X, pad, y: all labelled seconds (X fp16); idx: the training rows"""
        torch = self.torch
        y = y[idx]
        opt = torch.optim.AdamW(self.net.parameters(), lr=1e-3, weight_decay=1e-2)
        pw = torch.tensor([float((1 - y.mean()) / max(y.mean(), 1e-3))], dtype=torch.float32, device=self.dev)
        lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
        yt = torch.from_numpy(y.astype(np.float32))
        rng = np.random.default_rng(0)
        self.net.train()
        for _ in range(epochs):
            for i in np.array_split(rng.permutation(len(y)), max(1, len(y) // bs)):
                xb = torch.from_numpy(X[idx[i]].astype(np.float32)).to(self.dev)
                pb = torch.from_numpy(pad[idx[i]]).to(self.dev)
                loss = lossf(self.net(xb, pb), yt[torch.from_numpy(i)].to(self.dev))
                opt.zero_grad(); loss.backward(); opt.step()

    def predict(self, X, pad, bs=512):
        torch = self.torch
        self.net.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(X), bs):
                out.append(torch.sigmoid(self.net(torch.from_numpy(X[i:i + bs]).to(self.dev),
                                                  torch.from_numpy(pad[i:i + bs]).to(self.dev))).cpu().numpy())
        return np.concatenate(out)


# ------------------------------------------------------------------ scoring helpers
def e8_alarms(recs):
    out = {}
    for r in recs:
        cl = A.clusters(r, json.loads((A.WORK / "yolo_full" / f"{r}.json").read_text())["frames"])
        out[r] = A.merge([(c["start"] + A.STAT, c["last"]) for c in cl if c["dur"] >= A.STAT and c["kind"]])
    return out


def stretches(t, flag):
    out, s0 = [], None
    for i, x in enumerate(flag):
        if x and s0 is None:
            s0 = i
        if not x and s0 is not None:
            out.append((float(t[s0]) - 1, float(t[min(i + 1, len(t) - 1)]) + 1)); s0 = None
    if s0 is not None:
        out.append((float(t[s0]) - 1, float(t[-1]) + 1))
    return A.merge(out)


def evaluate(data, segs, recs, scores, thr, e8, hours):
    lab = np.concatenate([data[r]["lab"] for r in recs]); s = np.concatenate([scores[r] for r in recs])
    ok = np.isin(lab, CLASSES); lab, s = lab[ok], s[ok]
    dang = np.isin(lab, ["close", "on"])
    res = {"auc": Z.auc(s[dang], s[~dang]), "auc_traffic": Z.auc(s[dang], s[lab == "traffic"]),
           "auc_clear": Z.auc(s[dang], s[lab == "clear"])}
    p3 = {r: Z.persist(scores[r][:, None]) for r in recs}
    a = Z.track1(data, segs, recs, p3, thr)
    res.update(alarm_recall=a["recall"], alarm_false_h=a["false_h"])
    segl = [{"recording": r, "cls": c, "start": x, "end": y} for r in recs for x, y, c in segs[r]]
    pos = [s_ for s_ in segl if s_["cls"] in ("on", "close")]
    items = {r: [ab for ab in stretches(data[r]["t"], p3[r] >= thr) if not any(A.overlaps(ab[0], ab[1], x, y, 1.0) for x, y in e8[r])] for r in recs}
    caught_e8 = {i for i, s_ in enumerate(pos) if any(A.overlaps(x, y, s_["start"], s_["end"]) for x, y in e8[s_["recording"]])}
    caught_q = {i for i, s_ in enumerate(pos) if any(A.overlaps(x, y, s_["start"], s_["end"]) for x, y in items[s_["recording"]])}
    n = real = false = 0
    for r in recs:
        for x, y in items[r]:
            n += 1
            hit = {c for a_, b_, c in segs[r] if A.overlaps(x, y, a_, b_)} - {None}
            real += bool(hit & {"on", "close"}); false += bool(hit) and not hit & {"on", "close"}
    res.update(check_added=len(caught_q - caught_e8), check_items_h=n / hours, check_real=real / max(1, real + false),
               check_rf=f"{real}/{real + false}",
               cum_recall=len(caught_e8 | caught_q) / len(pos))
    return res


def join_parts():
    """V-JEPA part + the ResNet section of the ResNet part, keeping the hand-written "What it shows" section."""
    out = HERE / "classifiers_results.md"
    old = out.read_text() if out.exists() else ""
    notes = "\n## What it shows" + old.split("\n## What it shows", 1)[1] if "\n## What it shows" in old else ""
    vj = (PART / "classifiers_vjepa.md").read_text().rstrip()
    rn = "## " + (PART / "classifiers_resnet.md").read_text().split("\n## ", 1)[1].rstrip()
    out.write_text(vj + "\n\n" + rn + "\n" + notes)


def main() -> int:
    models = [m for m in ("vjepa", "resnet") if m in sys.argv_saved]
    if not models:
        import subprocess
        for m in ("vjepa", "resnet"):
            subprocess.run([sys.executable, __file__, m], check=True)
        join_parts()
        return 0
    L = ["# E32: classifiers on V-JEPA 2 (and ResNet-18) features, dataset v4", "",
         "Per second, leave-one-recording-out (each recording predicted by a model trained on the other 22). Danger = too close or "
         "on the tracks. Alarm = score >= threshold for 3 s (0.5 probability; 0 for the SVM). CHECK = such stretches with no "
         "YOLO + geometry alarm (+-1 s): real events added beyond YOLO (YOLO alone: 0.90 recall, 2.1 false/h).", ""]
    for model in models:
        tic = time.perf_counter()
        data, segs, recs = load(model)
        hours = sum(float(x["duration_s"]) for x in csv.DictReader(open(DS / "annotations" / "recordings.csv"))) / 3600
        e8 = e8_alarms(recs)
        n_lab = {c: int(sum((data[r]["lab"] == c).sum() for r in recs)) for c in CLASSES}
        print(model, "loaded", n_lab, f"{time.perf_counter() - tic:.0f} s", flush=True)
        names = ["logistic regression (E29)", "linear SVM", "k-nearest neighbours", "random forest", "gradient boosting", "MLP",
                 "logistic regression, 3 s of context", "attentive probe"]
        if model == "resnet":
            names = ["logistic regression (E29)", "gradient boosting", "logistic regression, 3 s of context", "attentive probe"]
        L += [f"## {'V-JEPA 2' if model == 'vjepa' else 'ResNet-18'}", "", f"Labelled seconds: " + ", ".join(f"{c} {v}" for c, v in n_lab.items()) + ".", "",
              "| Classifier | AUC danger vs safe | vs normal traffic | vs clear | Alarm: recall · false/h | CHECK: events added · items/h · precision on labelled clips | YOLO + CHECK recall | Time |",
              "|---|---|---|---|---|---|---|---|"]
        PX = None
        for name in names:
            t0 = time.perf_counter()
            scores = {}
            for r in recs:
                tr = [o for o in recs if o != r]
                if name == "attentive probe":
                    if PX is None:
                        PX, PPAD = Probe.batchify([D["patch_lab"][k] for o in recs for D in [data[o]] for k in range(len(D["patch_lab"]))],
                                                  [data[o]["extra"].astype(np.float16) for o in recs for _ in range(len(data[o]["patch_lab"]))])
                        PY = np.concatenate([np.isin(data[o]["lab"][data[o]["keep"]], ["close", "on"]) for o in recs])
                        PG = np.concatenate([[o] * len(data[o]["patch_lab"]) for o in recs])
                    pr = Probe(PX.shape[2] - 3); pr.fit(PX, PPAD, PY, np.where(PG != r)[0])
                    full = Z.unit(np.load(Z.FE / f"{r}.npz")[model].astype(np.float32))
                    Xt, pt = Probe.batchify(list(full), [data[r]["extra"]] * len(full))
                    scores[r] = pr.predict(Xt, pt)
                    continue
                feat = (lambda o: temporal(data[o]["pooled"])) if "context" in name else (lambda o: data[o]["pooled"])
                X = np.concatenate([feat(o)[data[o]["keep"]] for o in tr])
                y = np.concatenate([np.isin(data[o]["lab"][data[o]["keep"]], ["close", "on"]) for o in tr]).astype(int)
                clf = make(name).fit(X, y)
                scores[r] = score_of(clf, feat(r))
            thr = 0.0 if name == "linear SVM" else 0.5
            s = evaluate(data, segs, recs, scores, thr, e8, hours)
            row = (f"| {name} | {s['auc']:.3f} | {s['auc_traffic']:.3f} | {s['auc_clear']:.3f} | {s['alarm_recall']:.2f} · {s['alarm_false_h']:.1f} | "
                   f"+{s['check_added']} · {s['check_items_h']:.1f} · {s['check_real']:.0%} ({s['check_rf']}) | {s['cum_recall']:.2f} | {time.perf_counter() - t0:.0f} s |")
            L.append(row); print(row, flush=True)
            (PART / f"classifiers_{model}.md").write_text("\n".join(L) + "\n")
        # cross-site for the main ones
        L += ["", "Trained on one crossing, tested on the other (AUC danger vs safe):", "", "| Classifier | 10th → bicentennial | bicentennial → 10th |", "|---|---|---|"]
        for name in ("logistic regression (E29)", "gradient boosting"):
            cells = []
            for tr_site, te_site in (("10th", "bicentennial"), ("bicentennial", "10th")):
                tr = [o for o in recs if data[o]["site"] == tr_site]; te = [o for o in recs if data[o]["site"] == te_site]
                X = np.concatenate([data[o]["pooled"][data[o]["keep"]] for o in tr])
                y = np.concatenate([np.isin(data[o]["lab"][data[o]["keep"]], ["close", "on"]) for o in tr]).astype(int)
                clf = make(name).fit(X, y)
                lab = np.concatenate([data[o]["lab"][data[o]["keep"]] for o in te])
                sc = score_of(clf, np.concatenate([data[o]["pooled"][data[o]["keep"]] for o in te]))
                d = np.isin(lab, ["close", "on"])
                cells.append(f"{Z.auc(sc[d], sc[~d]):.3f}")
            L.append(f"| {name} | {cells[0]} | {cells[1]} |")
        L.append("")
        (PART / f"classifiers_{model}.md").write_text("\n".join(L) + "\n")
        del data
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
