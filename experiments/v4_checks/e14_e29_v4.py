"""E14 table on v4, extended with the E29 versions of V-JEPA 2 and ResNet-18 (labelled normal instead of 40 moments).

Same scoring as experiments/anomaly/evaluate.py (imported, dataset v4): clip score = max of the score held for 3 windows
within the clip +-1 s (A); YOLO + geometry alarms kept only if a candidate overlaps them (B). Candidates = stretches where
the held score reaches the threshold (gaps <= 2 s merged), as for the E14 methods.
E29 scores (data/vjepa_normal/scores, all computed without the recording being scored):
  old     median of 40 windows of the same video (= E14's V-JEPA / ResNet idea, but on the rail zone + too-close areas)
  clear   median of clear seconds of other recordings of the same camera setup
  bank    nearest clear / normal-traffic second of other recordings, same patch position
  clf     danger probability from a classifier trained on the other 22 recordings (v3 labels)

    RCS_DATASET=railway_crossing_stops_v4 .venv-vjepa/bin/python experiments/v4_checks/e14_e29_v4.py
Writes experiments/v4_checks/e14_e29_v4_results.md
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
os.environ.setdefault("RCS_DATASET", "railway_crossing_stops_v4")
sys.argv = [sys.argv[0]]
sys.path.insert(0, str(ROOT / "experiments" / "anomaly"))
import evaluate as EV  # noqa: E402

SC = ROOT / "data" / "vjepa_normal" / "scores"
METHODS = [(f"{k}_{m}_p3", f"{mn}, {lab}") for m, mn in (("vjepa", "V-JEPA 2"), ("resnet", "ResNet-18"))
           for k, lab in (("old", "40 moments, same video (area)"), ("clear", "clear normal, other recordings"),
                          ("bank", "clear + traffic bank"), ("clf", "classifier (labelled seconds)"))]


def cands_from(t, s, thr):
    on = np.where(s >= thr)[0]
    out = []
    for i in on:
        a, b = float(t[i]) - 1, float(t[min(i + 2, len(t) - 1)]) + 1
        if out and a - out[-1][1] <= 2:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def main() -> int:
    from sklearn.metrics import roc_auc_score
    assert EV.DS.name == "railway_crossing_stops_v4", EV.DS
    recs = sorted(p.stem for p in SC.glob("*.npz"))
    hours = sum(float(x["duration_s"]) for x in csv.DictReader(open(EV.DS / "annotations" / "recordings.csv"))
                if x["recording"] in recs) / 3600
    segs = EV.segments(set(recs))
    yolo = EV.yolo_alarms(recs)
    base = EV.gate_score(yolo, None, segs, recs, hours)
    sc = {r: dict(np.load(SC / f"{r}.npz")) for r in recs}
    L = ["# E14 on v4 with the E29 scores (labelled normal)", "",
         f"{len(recs)} recordings ({hours:.2f} h); clips: on track {sum(s['cls'] == 'on' for s in segs)}, "
         f"too close {sum(s['cls'] == 'close' for s in segs)}, safe {sum(s['cls'] == 'safe' for s in segs)}. "
         f"YOLO + geometry alone: recall {base['recall']:.2f}, {base['false_h']:.1f} false alarms/h, precision {base['precision']:.2f}.", "",
         "E14 rows (old method, old rail zone only) are copied from `experiments/anomaly/results_all_methods_v4.md`.", "",
         "| Method | AUC alarm-worthy vs safe | AUC on-track vs safe | AUC on-track vs too close | Gate: best false/h at recall >= 0.84 | "
         "Gate: best false/h at recall >= 0.90 | Gate: threshold set on one crossing, tested on the other (target 0.90) |",
         "|---|---|---|---|---|---|---|"]
    old = (HERE.parent / "anomaly" / "results_all_methods_v4.md").read_text().splitlines()
    for name in ("V-JEPA 2 (E5/E8)", "6a ResNet-18 features (ImageNet)"):
        a = next(l for l in old if l.startswith(f"| {name} |") and l.count("|") == 6).split("|")
        b = next(l for l in old if l.startswith(f"| {name} |") and "precision" in l).split("|")
        L.append(f"| E14: {name.strip()} |{a[2]}|{a[3]}|{a[4]}|{b[2]}|{b[3]}|{b[4]}|")
    for key, name in METHODS:
        clip = []
        for s in segs:
            if s["cls"] is None:
                continue
            t, p = sc[s["recording"]]["t"], sc[s["recording"]][key]
            sel = (t >= s["start"] - 1) & (t <= s["end"] + 1)
            clip.append((s["cls"], float(np.nanmax(p[sel])) if sel.any() else 0.0))

        def auc(pos, neg):
            y = [1] * sum(c in pos for c, _ in clip) + [0] * sum(c in neg for c, _ in clip)
            x = [v for c, v in clip if c in pos] + [v for c, v in clip if c in neg]
            return roc_auc_score(y, x)
        allp = np.concatenate([sc[r][key] for r in recs]); allp = allp[np.isfinite(allp)]
        rows = []
        for th in np.unique(np.quantile(allp, np.linspace(0.05, 0.999, 90))):
            cands = {r: cands_from(sc[r]["t"], np.nan_to_num(sc[r][key], nan=-1), th) for r in recs}
            rows.append((float(th), EV.gate_score(yolo, cands, segs, recs, hours), cands))

        def at(target):
            ok = [g for _, g, _ in rows if g["recall"] >= target - 1e-9]
            g = min(ok, key=lambda g: g["false_h"]) if ok else None
            return "not reachable" if g is None else f"{g['false_h']:.1f}/h (recall {g['recall']:.2f}, precision {g['precision']:.2f})"
        xs = []
        for train, test in (("10th", "bicentennial"), ("bicentennial", "10th")):
            tr = [r for r in recs if r.startswith(train)]; te = [r for r in recs if r.startswith(test)]
            htr, hte = hours * len(tr) / len(recs), hours * len(te) / len(recs)
            best = None
            for th, _, cands in rows:
                g = EV.gate_score({r: yolo[r] for r in tr}, cands, [s for s in segs if s["recording"] in tr], tr, htr)
                if g["recall"] >= 0.90 and (best is None or th > best[0]):
                    best = (th, cands)
            if best:
                g = EV.gate_score({r: yolo[r] for r in te}, best[1], [s for s in segs if s["recording"] in te], te, hte)
                xs.append(f"set on {train}, tested on {test}: recall {g['recall']:.2f}, false {g['false_h']:.1f}/h")
        L.append(f"| E29: {name} | {auc({'on', 'close'}, {'safe'}):.2f} | {auc({'on'}, {'safe'}):.2f} | "
                 f"{auc({'on'}, {'close'}):.2f} | {at(0.84)} | {at(0.90)} | {'; '.join(xs)} |")
    text = "\n".join(L)
    print(text)
    (HERE / "e14_e29_v4_results.md").write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
