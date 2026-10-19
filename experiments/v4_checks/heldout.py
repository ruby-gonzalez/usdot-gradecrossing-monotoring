"""Tier 1 #1: honest test of the Track 1 geometry settings (v4 labels).

Until now each setting (footprint, zone, "too close" rule, E16-E19) was chosen on the same 3.8 h it was scored on.
Here the setting is chosen WITHOUT the recording (or crossing) it is scored on:
  LORO        for each recording, pick the best of the 28 settings on the other 22 recordings, apply it to this one
  cross-site  pick on one crossing, test on the other
  in-sample   pick on all 23 (what the earlier reports effectively did)
"Best" is recall-first: the highest recall, and among settings within 0.01 of it, the fewest false alarms per hour.

Settings (28): footprint {box 1/4 (E8), cut-off-box rule, mask 1/4, mask 1/2} x zone {old, redrawn} x too close
{distance 0.5 / 0.75 / 1.0 box-heights, drawn too-close areas (redrawn zone only)}. Stops = E8 (YOLO11n, IoU >= 0.5, 3 s).

    .venv-vjepa/bin/python experiments/v4_checks/heldout.py
Writes experiments/v4_checks/heldout_results.md
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.argv = [sys.argv[0]]
sys.path.insert(0, str(ROOT / "experiments" / "railwayvids" / "geometry"))
import error_audit as A  # noqa: E402
import fix1_footprint as F1  # noqa: E402
import fix2_zones as Z  # noqa: E402
import fix12_combo as C  # noqa: E402

DS = ROOT / "data" / "railway_crossing_stops_v4"
FAMS = [("box", 0.25, "box 1/4"), ("trunc", None, "cut-off-box rule"), ("mask", 0.25, "mask 1/4"), ("mask", 0.5, "mask 1/2")]
DISTS = (0.5, 0.75, 1.0)


def cls_of(sub):
    return "on" if sub in A.ON else "close" if sub in A.CLOSE_SUB else "safe" if sub in A.SAFE else None


def main() -> int:
    segl = [{"recording": s["recording"], "cls": cls_of(s["sublabel"]), "start": float(s["event_start_s"]),
             "end": float(s["event_end_s"])} for s in csv.DictReader(open(DS / "annotations" / "segments.csv"))]
    recs = sorted(p.stem for p in (A.WORK / "yolo_full").glob("*.json"))
    hours = {r: float(x["duration_s"]) / 3600 for x in csv.DictReader(open(DS / "annotations" / "recordings.csv"))
             for r in [x["recording"]]}
    cl = {r: A.clusters(r, json.loads((A.WORK / "yolo_full" / f"{r}.json").read_text())["frames"]) for r in recs}
    zm = {r: Z.masks(json.loads((Z.Z2 / f"{r}.json").read_text())) for r in recs}
    store = C.collect_masks(recs, cl, zm)
    # per stop: (on-overlap, distance in box-heights, too-close-area overlap) for each footprint family and zone
    feats = {}
    for r in recs:
        old = A.zone(r)[:2]
        for zone, (rail, dt, appr) in (("old", (old[0], old[1], None)), ("new", zm[r])):
            for fam, f, fname in FAMS:
                rows = []
                for c in cl[r]:
                    if c["dur"] < A.STAT:
                        continue
                    pix = C.footprint_pixels(c, store, r, fam, f)
                    ov = np.median([float((rail[ys, xs] > 0).mean()) for ys, xs, h in pix])
                    d = np.median([float(dt[ys, xs].min()) / h for ys, xs, h in pix])
                    a = np.median([float((appr[ys, xs] > 0).mean()) for ys, xs, h in pix]) if appr is not None else 0.0
                    rows.append((c["start"] + A.STAT, c["last"], ov, d, a))
                feats[(r, zone, fname)] = rows
    configs = [(fname, zone, rule) for fname in [x[2] for x in FAMS] for zone in ("old", "new")
               for rule in [f"dist {d}" for d in DISTS] + (["areas"] if zone == "new" else [])]

    def alarms(cfg, r, pol):
        fname, zone, rule = cfg
        out = []
        for a, b, ov, d, ar in feats[(r, zone, fname)]:
            if ov >= 0.05:
                k = "on"
            elif rule == "areas":
                k = "close" if ar >= 0.05 else None
            else:
                k = "close" if d <= float(rule.split()[1]) else None
            if k and (pol == "merged" or k == "on"):
                out.append((a, b))
        return A.merge(out)

    def score(al, rs, pol):
        return F1.score(al, segl, rs, pol, sum(hours[r] for r in rs))

    CRIT = {"max recall": None, "max recall, <= 3 false/h": 3.0, "best F1": "f1"}

    def pick(rs, pol, cache, crit="max recall"):
        res = []
        for cfg in configs:
            s = score({r: cache[(cfg, r)] for r in rs}, rs, pol)
            res.append((s["recall"], -s["false_h"], s["F1"], cfg))
        lim = CRIT[crit]
        if lim == "f1":
            return max(res, key=lambda x: x[2])[3]
        if lim is not None:
            ok = [x for x in res if -x[1] <= lim]
            res = ok or [max(res, key=lambda x: x[1])]
        best = max(x[0] for x in res)
        return max((x for x in res if x[0] >= best - 0.01), key=lambda x: x[1])[3]

    L = ["# Tier 1 #1: Track 1 settings chosen without the data they are scored on (v4 labels)", "",
         f"{len(configs)} settings. Three ways of choosing: highest recall (then fewest false alarms within 0.01); highest recall with "
         "<= 3 false alarms/h on the recordings used for choosing; best F1.", ""]
    for pol, title in (("merged", "Merged policy (on the tracks OR too close)"), ("on", "On-track policy")):
        cache = {(cfg, r): alarms(cfg, r, pol) for cfg in configs for r in recs}
        e8 = score({r: cache[(("box 1/4", "old", "dist 0.75"), r)] for r in recs}, recs, pol)
        L += [f"## {title}", "", f"Fixed E8 (box 1/4, old zone, distance 0.75): recall {e8['recall']:.2f} ({e8['caught']}/{e8['n']}), "
              f"{e8['false_h']:.1f} false alarms/h, precision {e8['precision']:.2f}.", "",
              "| Choice rule | Chosen how | Setting(s) chosen | Recall | False alarms / h | Precision |", "|---|---|---|---|---|---|"]
        from collections import Counter
        for crit in CRIT:
            ins_cfg = pick(recs, pol, cache, crit)
            ins = score({r: cache[(ins_cfg, r)] for r in recs}, recs, pol)
            loro, chosen = {}, []
            for r in recs:
                cfg = pick([o for o in recs if o != r], pol, cache, crit)
                loro[r] = cache[(cfg, r)]; chosen.append(cfg)
            lo = score(loro, recs, pol)
            cs, cs_cfg = {}, {}
            for tune, test in (("10th", "bicentennial"), ("bicentennial", "10th")):
                cfg = pick([r for r in recs if r.startswith(tune)], pol, cache, crit); cs_cfg[test] = cfg
                for r in recs:
                    if r.startswith(test):
                        cs[r] = cache[(cfg, r)]
            cx = score(cs, recs, pol)
            top = Counter(" / ".join(c) for c in chosen).most_common(2)
            L += [f"| {crit} | in-sample (all 23) | {' / '.join(ins_cfg)} | {ins['recall']:.2f} ({ins['caught']}/{ins['n']}) | {ins['false_h']:.1f} | {ins['precision']:.2f} |",
                  f"| {crit} | **leave one recording out** | {', '.join(f'{k} ({v}x)' for k, v in top)} | **{lo['recall']:.2f}** ({lo['caught']}/{lo['n']}) | **{lo['false_h']:.1f}** | {lo['precision']:.2f} |",
                  f"| {crit} | **cross-site** | 10th: {' / '.join(cs_cfg['10th'])}; bic: {' / '.join(cs_cfg['bicentennial'])} | **{cx['recall']:.2f}** ({cx['caught']}/{cx['n']}) | **{cx['false_h']:.1f}** | {cx['precision']:.2f} |"]
        L.append("")
        L += ["All settings scored on all 23 recordings (for reference):", "", "| Setting | Recall | False alarms / h |", "|---|---|---|"]
        for cfg in configs:
            s = score({r: cache[(cfg, r)] for r in recs}, recs, pol)
            L.append(f"| {' / '.join(cfg)} | {s['recall']:.2f} | {s['false_h']:.1f} |")
        L.append("")
    text = "\n".join(L)
    print(text)
    (HERE / "heldout_results.md").write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
