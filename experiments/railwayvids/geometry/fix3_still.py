"""E18 (fix 3 of the E15 audit): a stricter standing-still test. Compared with E8 alone (old zones, box footprint).

E8: a stop = boxes that keep an IoU >= 0.5 with the first box of the group, gaps <= 1 s, for >= 3 s. The audit
found crawling cars and long trucks (whose large boxes keep overlapping while they move) passing this test.

  3a still point k   inside each E8 group, the stop only counts while the box's bottom-centre point stays within
                     k box-heights of where the still stretch began (k = 0.1, 0.2, 0.3); a stretch must last >= 3 s
  3b IoU t           E8 grouping with IoU >= t (0.6, 0.7, 0.8) instead of 0.5
Everything else as E8 (decision on the median box of the stop, footprint = bottom quarter, 0.75 box-heights).

    .venv-vjepa/bin/python experiments/railwayvids/geometry/fix3_still.py
Writes fix3_results.md
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.argv = [sys.argv[0]]
sys.path.insert(0, str(HERE))
import error_audit as A  # noqa: E402
import fix1_footprint as F1  # noqa: E402

HOURS = 226.2 / 60


def still_stops(r, cl, k):
    """Split each E8 group into still stretches (bottom-centre within k * median height of the stretch start)."""
    out = []
    for c in cl:
        if c["dur"] < A.STAT:
            continue
        B = np.stack(c["boxes"]); T = np.array(c["times"])
        p = np.stack([(B[:, 0] + B[:, 2]) / 2, B[:, 3]], 1); h = np.median(B[:, 3] - B[:, 1])
        j = 0
        while j < len(T):
            i = j
            while i + 1 < len(T) and np.hypot(*(p[i + 1] - p[j])) <= k * h:
                i += 1
            if T[i] - T[j] >= A.STAT:
                box = np.median(B[j:i + 1], axis=0)
                ov, d = A.geom(r, box)
                kind = "on" if ov >= 0.05 else ("close" if d <= A.CLOSE else None)
                if kind:
                    out.append((T[j] + A.STAT, T[i], kind))
            j = i + 1
    return out


def iou_stops(r, frames, t):
    old = A.MIN_IOU
    A.MIN_IOU = t
    try:
        cl = A.clusters(r, frames)
    finally:
        A.MIN_IOU = old
    return [(c["start"] + A.STAT, c["last"], c["kind"]) for c in cl if c["dur"] >= A.STAT and c["kind"]]


def main() -> int:
    segs = []
    for s in csv.DictReader(open(A.DS / "annotations" / "segments.csv")):
        sub = s["sublabel"]
        cls = "on" if sub in A.ON else "close" if sub in A.CLOSE_SUB else "safe" if sub in A.SAFE else None
        segs.append({"recording": s["recording"], "cls": cls, "start": float(s["event_start_s"]), "end": float(s["event_end_s"])})
    recs = sorted(p.stem for p in (A.WORK / "yolo_full").glob("*.json"))
    frames = {r: json.loads((A.WORK / "yolo_full" / f"{r}.json").read_text())["frames"] for r in recs}
    cl = {r: A.clusters(r, frames[r]) for r in recs}
    variants = {"E8 (IoU >= 0.5)": {r: [(c["start"] + A.STAT, c["last"], c["kind"]) for c in cl[r] if c["dur"] >= A.STAT and c["kind"]] for r in recs}}
    for k in (0.1, 0.2, 0.3):
        variants[f"3a: bottom point within {k} box-heights"] = {r: still_stops(r, cl[r], k) for r in recs}
    for t in (0.6, 0.7, 0.8):
        variants[f"3b: IoU >= {t}"] = {r: iou_stops(r, frames[r], t) for r in recs}
    site = {s: [r for r in recs if r.startswith(s)] for s in ("10th", "bicentennial")}
    hs = {s: HOURS * len(v) / len(recs) for s, v in site.items()}
    cases = json.load(open(HERE / "error_audit_cases.json"))
    L = ["# E18: Fix 3 - stricter standing-still test", "",
         "E8 detections, old zones, box footprint; only the standing-still test changes. Continuous 3.8 h, scored as E8.", ""]
    effects = []
    for pol, title in (("on", "On-track policy"), ("merged", "Merged policy (on the tracks OR too close)")):
        L += [f"## {title}", "", "| Standing-still test | Recall | False/h | Precision | F1 | 10th: recall / false/h | bicentennial: recall / false/h |",
              "|---|---|---|---|---|---|---|"]
        for name, ev in variants.items():
            al = {r: A.merge([(a, b) for a, b, k in ev[r] if pol == "merged" or k == "on"]) for r in recs}
            a = F1.score(al, segs, recs, pol, HOURS); x = {s: F1.score(al, segs, site[s], pol, hs[s]) for s in site}
            L.append(f"| {name} | {a['recall']:.2f} ({a['caught']}/{a['n']}) | {a['false_h']:.1f} | {a['precision']:.2f} | {a['F1']:.2f} | "
                     f"{x['10th']['recall']:.2f} / {x['10th']['false_h']:.1f} | {x['bicentennial']['recall']:.2f} / {x['bicentennial']['false_h']:.1f} |")
            if pol == "merged" and not name.startswith("E8"):
                alo = {r: A.merge([(a, b) for a, b, k in ev[r] if k == "on"]) for r in recs}
                fixed, tot = Counter(), Counter()
                for c in cases:
                    cat = c["checked"].split(":")[0]
                    if c["type"] == "false_alarm":
                        tot["FA " + cat] += 1; fixed["FA " + cat] += not any(A.overlaps(a, b, c["start"], c["end"], 0) for a, b in al[c["recording"]])
                effects.append(f"- {name}: removes audited false alarms " + ", ".join(f"{k} {fixed[k]}/{tot[k]}" for k in sorted(tot) if fixed[k]))
        L.append("")
    L += ["Audited merged-policy false alarms removed (E15 categories):", ""] + effects
    text = "\n".join(L)
    print(text)
    (HERE / A.tagged("fix3_results.md")).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
