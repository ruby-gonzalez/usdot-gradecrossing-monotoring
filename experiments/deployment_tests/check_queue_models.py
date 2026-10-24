"""Which model for the CHECK queue? k-nearest neighbours (best queue in E32) against logistic regression, in the full
confidence-level pipeline of confidence_levels.py (Track 1, merged policy, v4 labels).

Levels as in confidence_levels.py: HIGH = YOLO + geometry alarm (E8) during which V-JEPA classifier or ResNet-18 bank
agrees (the "either" row); NORMAL = the other YOLO alarms; CHECK = queue-model score >= threshold held 3 s, with no YOLO
alarm within 1 s. Only the CHECK model changes:
  LR (published)   logistic regression from the scores/ cache (v3 labels), the row in confidence_levels_results.md
  LR v4            the same classifier retrained on v4 labels (E32)
  kNN k            k-nearest neighbours (PCA-128, cosine, distance-weighted; E32 used k = 25), v4 labels
  kNN, other crossing   memory = labelled seconds of the OTHER crossing only (a new site with no labels of its own)
  kNN, same setup       memory = labelled seconds of other recordings of the same camera setup only
Every recording is scored by a model whose memory / training excludes it. Thresholds 0.4 / 0.5 / 0.6 for kNN.
Also: which real events each queue adds (overlap of kNN and LR), and the queue items at unlabelled moments.

    .venv-vjepa/bin/python experiments/deployment_tests/check_queue_models.py
Writes experiments/deployment_tests/check_queue_models_results.md; scores to data/vjepa_normal/scores_e32/<rec>.npz
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.argv = [sys.argv[0]]
sys.path.insert(0, str(ROOT / "experiments" / "vjepa_normal"))
import classifiers as C  # noqa: E402

Z, A = C.Z, C.A
DS = ROOT / "data" / "railway_crossing_stops_v4"
SC = ROOT / "data" / "vjepa_normal" / "scores"
OUT = ROOT / "data" / "vjepa_normal" / "scores_e32"


def knn(k):
    from sklearn.decomposition import PCA
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import Normalizer, StandardScaler
    return make_pipeline(StandardScaler(), PCA(128, random_state=0), Normalizer(), KNeighborsClassifier(k, weights="distance"))


def setup_of(r):
    return json.loads((A.WORK / "zones" / f"{r}.json").read_text())["setup"]


def loo_scores(data, recs, model, memory):
    """memory(r, o) -> True if recording o may be in r's training set / memory"""
    out = {}
    for r in recs:
        tr = [o for o in recs if o != r and memory(r, o)]
        X = np.concatenate([data[o]["pooled"][data[o]["keep"]] for o in tr])
        y = np.concatenate([np.isin(data[o]["lab"][data[o]["keep"]], ["close", "on"]) for o in tr]).astype(int)
        out[r] = C.score_of(model().fit(X, y), data[r]["pooled"])
    return out


def main() -> int:
    tic = time.perf_counter()
    segl = [{"recording": s["recording"], "cls": Z.cls_of(s["sublabel"]), "start": float(s["event_start_s"]),
             "end": float(s["event_end_s"])} for s in csv.DictReader(open(DS / "annotations" / "segments.csv"))]
    hours = sum(float(x["duration_s"]) for x in csv.DictReader(open(DS / "annotations" / "recordings.csv"))) / 3600
    data, segs, recs = C.load("vjepa")
    S = {r: dict(np.load(SC / f"{r}.npz")) for r in recs}
    e8 = C.e8_alarms(recs)
    site = {r: r.split("_")[0] for r in recs}; setup = {r: setup_of(r) for r in recs}

    # ---- queue scores (per second; persistence = min over 3 windows)
    raw = {"LR (published, v3 labels)": {r: S[r]["clf_vjepa"] for r in recs},
           "LR v4": loo_scores(data, recs, lambda: C.make("logistic regression (E29)"), lambda r, o: True)}
    for k in (10, 25, 50):
        raw[f"kNN k={k}"] = loo_scores(data, recs, lambda k=k: knn(k), lambda r, o: True)
    raw["kNN k=25, other crossing only"] = loo_scores(data, recs, lambda: knn(25), lambda r, o: site[o] != site[r])
    raw["kNN k=25, same camera setup only"] = loo_scores(data, recs, lambda: knn(25), lambda r, o: setup[o] == setup[r])
    p3 = {name: {r: Z.persist(v[r][:, None]) for r in recs} for name, v in raw.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    key = lambda n: n.split(",")[0].replace(" ", "_").replace("=", "").replace("(", "").replace(")", "") + ("_other" if "other" in n else "_setup" if "setup" in n else "")
    for r in recs:
        np.savez_compressed(OUT / f"{r}.npz", t=data[r]["t"], **{key(n): raw[n][r].astype(np.float32) for n in raw})
    print("scores", f"{time.perf_counter() - tic:.0f} s", flush=True)

    # ---- HIGH / NORMAL exactly as confidence_levels.py ("either" agreement)
    def gval(r, k, a, b):
        t = S[r]["t"]; sel = (t >= a - 1) & (t <= b + 1)
        return float(np.nanmax(S[r][k][sel])) if sel.any() else -np.inf

    def agree_flags(k):
        gv = {r: [gval(r, k, a, b) for a, b in e8[r]] for r in recs}
        flags = {}
        for tune, test in (("10th", "bicentennial"), ("bicentennial", "10th")):
            caught = []
            for s in segl:
                if not s["recording"].startswith(tune) or s["cls"] not in ("on", "close"):
                    continue
                hits = [g for (a, b), g in zip(e8[s["recording"]], gv[s["recording"]]) if A.overlaps(a, b, s["start"], s["end"])]
                if hits:
                    caught.append(max(hits))
            thr = float(np.quantile(caught, 0.05))
            for r in recs:
                if r.startswith(test):
                    flags[r] = [g >= thr for g in gv[r]]
        return flags

    vj, rn = agree_flags("clf_vjepa_p3"), agree_flags("bank_resnet_p3")
    high = {r: [ab for ab, a, b in zip(e8[r], vj[r], rn[r]) if a or b] for r in recs}
    low = {r: [ab for ab, a, b in zip(e8[r], vj[r], rn[r]) if not (a or b)] for r in recs}
    pos = [s for s in segl if s["cls"] in ("on", "close")]

    def caught_by(al):
        return {i for i, s in enumerate(pos) if any(A.overlaps(a, b, s["start"], s["end"]) for a, b in al[s["recording"]])}

    def describe(al):
        n = real = false = unl = 0
        for r in recs:
            for a, b in al[r]:
                n += 1
                hit = {s["cls"] for s in segl if s["recording"] == r and A.overlaps(a, b, s["start"], s["end"])} - {None}
                real += bool(hit & {"on", "close"}); false += bool(hit) and not hit & {"on", "close"}; unl += not hit
        return n, real, false, unl

    yolo = caught_by(high) | caught_by(low)
    n_h, r_h, f_h, _ = describe(high); n_l, r_l, f_l, _ = describe(low)
    L = ["# Which model for the CHECK queue (full confidence-level pipeline, Track 1, merged policy, v4 labels)", "",
         f"{len(pos)} alarm-worthy clips; {hours:.2f} h. HIGH / NORMAL unchanged: HIGH {n_h / hours:.1f}/h, "
         f"{r_h}/{r_h + f_h} correct; NORMAL {n_l / hours:.1f}/h, {r_l}/{r_l + f_l} correct; YOLO recall "
         f"{len(yolo) / len(pos):.2f} ({len(yolo)}/{len(pos)}). Only the CHECK model changes.", "",
         "Precision = CHECK items on alarm-worthy clips / items on any labelled clip. Events per 10 items = real events "
         "added beyond YOLO per 10 CHECK items (the reviewer's yield).", "",
         "| CHECK model | Threshold | CHECK items / h | Precision | At unlabelled moments | Events added beyond YOLO | "
         "Events per 10 items | Cumulative recall |", "|---|---|---|---|---|---|---|---|"]
    queues = {}
    for name in raw:
        for thr in ((0.5,) if name.startswith("LR") else (0.4, 0.5, 0.6)):
            ex = {}
            for r in recs:
                ex[r] = [ab for ab in C.stretches(data[r]["t"], p3[name][r] >= thr)
                         if not any(A.overlaps(ab[0], ab[1], a, b, 1.0) for a, b in e8[r])]
            n, real, false, unl = describe(ex)
            add = caught_by(ex) - yolo
            queues[(name, thr)] = (ex, add)
            L.append(f"| {name} | {thr} | {n / hours:.1f} | {real / max(1, real + false):.2f} ({real}/{real + false}) | "
                     f"{unl / max(1, n):.0%} | +{len(add)} | {10 * len(add) / max(1, n):.1f} | "
                     f"{len(yolo | add) / len(pos):.2f} ({len(yolo | add)}/{len(pos)}) |")
            print(L[-1], flush=True)

    # ---- which events: kNN vs the published LR queue
    a_lr = queues[("LR (published, v3 labels)", 0.5)][1]; a_kn = queues[("kNN k=25", 0.5)][1]
    a_v4 = queues[("LR v4", 0.5)][1]
    missed = set(range(len(pos))) - yolo
    L += ["", "## Which real events the queues add (of the "
          f"{len(missed)} alarm-worthy clips YOLO + geometry misses)", "",
          f"- LR (published) adds {len(a_lr)}, LR v4 {len(a_v4)}, kNN k=25 {len(a_kn)}.",
          f"- Both LR (published) and kNN: {len(a_lr & a_kn)}; only LR: {len(a_lr - a_kn)}; only kNN: {len(a_kn - a_lr)}; "
          f"either: {len(a_lr | a_kn)} (cumulative recall {len(yolo | a_lr | a_kn) / len(pos):.2f}).",
          f"- Still missed by YOLO and both queues: {len(missed - a_lr - a_kn)}.", "",
          "| Clip | Class | Start–end (s) | LR (published) | kNN k=25 |", "|---|---|---|---|---|"]
    for i in sorted(missed, key=lambda i: (pos[i]["recording"], pos[i]["start"])):
        s = pos[i]
        L.append(f"| {s['recording']} | {s['cls']} | {s['start']:.0f}–{s['end']:.0f} | {'yes' if i in a_lr else ''} | {'yes' if i in a_kn else ''} |")
    # union queue
    ex_u = {r: A.merge(queues[("LR (published, v3 labels)", 0.5)][0][r] + queues[("kNN k=25", 0.5)][0][r]) for r in recs}
    n, real, false, unl = describe(ex_u)
    L += ["", f"Union of the two queues: {n / hours:.1f} items/h, precision {real / max(1, real + false):.2f} ({real}/{real + false}), "
          f"+{len(caught_by(ex_u) - yolo)} events.", ""]
    text = "\n".join(L)
    print(text)
    (HERE / f"check_queue_models_results{os.environ.get('RCS_OUT_TAG', '')}.md").write_text(text + "\n")
    print(f"{time.perf_counter() - tic:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
