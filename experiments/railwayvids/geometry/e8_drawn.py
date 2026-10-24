"""E39: E8 on the hand-drawn zones (data/zones_v2: rail zone + too-close areas) as the new Track 1 baseline.

Same YOLO11n detections (5 fps), same stop grouping (IoU >= 0.5 with the first box for >= 3 s) and footprint (bottom
quarter of the median box) as E8. Only the zones and the too-close rule change:
  e8              the old band over the rails (make_zones.py); too close = within 0.75 box-heights of it
  drawn, dist     the drawn rail zone; too close = within 0.75 box-heights of it
  drawn, area t   the drawn rail zone; too close = >= t of the footprint in a drawn too-close area (t = 5/10/25/50 %)
  drawn, both t   too close by either rule
On the tracks = >= 5% of the footprint in the rail zone, in every variant. Scored as E8 (v4 labels, 3.8 h).
Choice of the too-close rule without peeking at the test crossing: on one crossing, among the variants that catch at
least as many real events as E8 there, take the best F1; report it on the other crossing.

    .venv-vjepa/bin/python experiments/railwayvids/geometry/e8_drawn.py
Writes e8_drawn_results.md
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("RCS_DATASET", "railway_crossing_stops_v4")
HERE = Path(__file__).resolve().parent
sys.argv = [sys.argv[0]]
sys.path.insert(0, str(HERE))
import error_audit as A  # noqa: E402
import fix1_footprint as F1  # noqa: E402

VARIANTS = [("e8", "dist", 0.05)] + [("drawn", "dist", 0.05)] + \
           [("drawn", c, t) for c in ("area", "both") for t in (0.05, 0.10, 0.25, 0.50)]


def name(v):
    z, c, t = v
    return "E8: old rail band" if z == "e8" else f"drawn, {c}" + ("" if c == "dist" else f" {t:.0%}")


def alarms(recs, fy):
    out = {}
    for r in recs:
        cl = A.clusters(r, fy[r])
        out[r] = [(c["start"] + A.STAT, c["last"], c["kind"]) for c in cl if c["dur"] >= A.STAT and c["kind"]]
    return out


def main() -> int:
    segs = []
    for s in csv.DictReader(open(A.DS / "annotations" / "segments.csv")):
        sub = s["sublabel"]
        cls = "on" if sub in A.ON else "close" if sub in A.CLOSE_SUB else "safe" if sub in A.SAFE else None
        segs.append({"recording": s["recording"], "site": s["site"], "cls": cls, "start": float(s["event_start_s"]), "end": float(s["event_end_s"])})
    recs = sorted(p.stem for p in (A.WORK / "yolo_full").glob("*.json"))
    fy = {r: json.loads((A.WORK / "yolo_full" / f"{r}.json").read_text())["frames"] for r in recs}
    site_recs = {s: [r for r in recs if r.startswith(s)] for s in ("10th", "bicentennial")}
    hrs = {s: F1.HOURS * len(v) / len(recs) for s, v in site_recs.items()}
    res = {}
    for v in VARIANTS:
        A.EP.configure(*v)
        ev = alarms(recs, fy)
        for pol in ("on", "merged"):
            al = {r: A.merge([(a, b) for a, b, k in ev[r] if pol == "merged" or k == "on"]) for r in recs}
            res[(v, pol, "all")] = F1.score(al, segs, recs, pol, F1.HOURS)
            for s, rr in site_recs.items():
                res[(v, pol, s)] = F1.score(al, segs, rr, pol, hrs[s])
        print(name(v), f"merged {res[(v, 'merged', 'all')]['recall']:.2f} / {res[(v, 'merged', 'all')]['false_h']:.1f}", flush=True)
    A.EP.configure()
    L = ["# E39: E8 on the hand-drawn zones (rail zone + too-close areas)", "",
         "Same YOLO11n detections, stop grouping and box footprint as E8; v4 labels, all 23 recordings (3.8 h).", ""]
    for pol, title in (("merged", "Merged policy (on the tracks or too close)"), ("on", "On-track policy (alarm only on the tracks)")):
        L += [f"## {title}", "", "| Zones / too-close rule | Recall | False/h | Precision | F1 | 10th: recall / false/h | bicentennial: recall / false/h |",
              "|---|---|---|---|---|---|---|"]
        for v in VARIANTS:
            a = res[(v, pol, "all")]; t_ = res[(v, pol, "10th")]; b = res[(v, pol, "bicentennial")]
            L.append(f"| {name(v)} | {a['recall']:.2f} ({a['caught']}/{a['n']}) | {a['false_h']:.1f} | {a['precision']:.2f} | {a['F1']:.2f} | "
                     f"{t_['recall']:.2f} / {t_['false_h']:.1f} | {b['recall']:.2f} / {b['false_h']:.1f} |")
        L.append("")
    L += ["## Choosing the too-close rule on one crossing, testing on the other (merged policy)", "",
          "Among the drawn-zone variants that catch at least as many real events as E8 on the tuning crossing, the best F1 there.", "",
          "| Tuned on | Chosen | Tested on | Recall | False/h | E8 on the same crossing |", "|---|---|---|---|---|---|"]
    for tune, test in (("10th", "bicentennial"), ("bicentennial", "10th")):
        base = res[(VARIANTS[0], "merged", tune)]["recall"]
        ok = [v for v in VARIANTS[1:] if res[(v, "merged", tune)]["recall"] >= base] or VARIANTS[1:]
        best = max(ok, key=lambda v: res[(v, "merged", tune)]["F1"])
        t_ = res[(best, "merged", test)]; e = res[(VARIANTS[0], "merged", test)]
        L.append(f"| {tune} | {name(best)} | {test} | {t_['recall']:.2f} | {t_['false_h']:.1f} | {e['recall']:.2f} / {e['false_h']:.1f} |")
    L.append("")
    p = HERE / "e8_drawn_results.md"
    old = p.read_text() if p.exists() else ""
    notes = "\n## What it shows" + old.split("\n## What it shows", 1)[1] if "\n## What it shows" in old else ""
    p.write_text("\n".join(L) + "\n" + notes)
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
