"""E29/E30: per-second scores for every recording, cached for the gate test and candidate discovery.

For V-JEPA 2 and ResNet-18 (features from extract.py), per window (one per second):
  old_<m>     max over area patches of the distance to the median of 40 windows of the same video (E5/E8 style)
  clear_<m>   ... to the median of clear seconds of other recordings of the same camera setup
  bank_<m>    ... to the nearest clear / normal-traffic second of other recordings, same patch position
  clf_<m>     probability of danger (too close / on the tracks) from a logistic regression trained on the other
              22 recordings (leave-one-recording-out; pooled mean + max patch features + clear distances)
Each also as `<name>_p3`: held for 3 windows (min over 3 consecutive windows; for distances per patch, then max).

    .venv-vjepa/bin/python experiments/vjepa_normal/scores.py
Writes data/vjepa_normal/scores/<rec>.npz (t, lab and all scores)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze as Z  # noqa: E402

OUT = Z.ROOT / "data" / "vjepa_normal" / "scores"


def main() -> int:
    from sklearn.linear_model import LogisticRegression
    OUT.mkdir(parents=True, exist_ok=True)
    tic = time.perf_counter()
    data, segs, recs = Z.load()
    print(f"loaded {len(recs)} recordings in {time.perf_counter() - tic:.0f} s", flush=True)
    res = {r: {"t": data[r]["t"], "lab": data[r]["lab"].astype(str)} for r in recs}
    for m in ("vjepa", "resnet"):
        dclear = {}
        for r in recs:
            D = data[r]
            d_old = Z.dist_to(D, m, Z.ref_old(D, m))
            cref = {p: Z.unit(np.median(v, axis=0)) for p, v in Z.pooled(data, r, m, ["clear"]).items()}
            d_clear = Z.dist_to(D, m, cref); dclear[r] = d_clear
            d_bank = Z.bank_dist(D, m, Z.pooled(data, r, m, ["clear", "traffic"], n=200))
            for k, d in (("old", d_old), ("clear", d_clear), ("bank", d_bank)):
                res[r][f"{k}_{m}"] = np.nanmax(d, axis=1)
                res[r][f"{k}_{m}_p3"] = Z.persist(d)
        print(f"{m}: distances done ({time.perf_counter() - tic:.0f} s)", flush=True)
        feats, X, Y, G = {}, [], [], []
        for r in recs:
            D = data[r]; f = D[m]; dc = dclear[r]
            x = np.nan_to_num(np.concatenate([f.mean(1), f.max(1), np.c_[np.nanmax(dc, 1), np.nanmean(dc, 1)]], axis=1))
            feats[r] = x
            keep = np.isin(D["lab"], Z.CLASSES)
            X.append(x[keep]); Y.append(np.isin(D["lab"][keep], ["close", "on"]).astype(int)); G += [r] * int(keep.sum())
        X, Y, G = np.concatenate(X), np.concatenate(Y), np.array(G)
        for r in recs:
            tr = G != r
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            clf = LogisticRegression(C=0.05, max_iter=2000, class_weight="balanced").fit((X[tr] - mu) / sd, Y[tr])
            p = clf.predict_proba((feats[r] - mu) / sd)[:, 1]
            res[r][f"clf_{m}"] = p
            res[r][f"clf_{m}_p3"] = Z.persist(p[:, None])
        print(f"{m}: classifier done ({time.perf_counter() - tic:.0f} s)", flush=True)
    for r in recs:
        np.savez(OUT / f"{r}.npz", **res[r])
    print(f"wrote {OUT} ({time.perf_counter() - tic:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
