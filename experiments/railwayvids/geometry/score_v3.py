"""Track 1 scores on railway_crossing_stops_v2 vs v3 (v2 + Ruby's labels), same alarms as E8 / E19.

v3 changes what is scored: 59 near_unspecified segments get a scorable sub-label, 5 unsure clips become moving,
and 164 new segments (mostly moving) are added where the scanners alarmed. Alarms that overlap no labelled segment
are not counted either way, so new safe segments can turn uncounted alarms into false alarms.

    .venv-vjepa/bin/python experiments/railwayvids/geometry/score_v3.py
Writes score_v3_results.md
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.argv = [sys.argv[0]]
sys.path.insert(0, str(HERE))
import error_audit as A  # noqa: E402
import fix1_footprint as F1  # noqa: E402
import fix2_zones as Z  # noqa: E402
import fix12_combo as C  # noqa: E402

DATASETS = {"v2": ROOT / "data" / "railway_crossing_stops_v2", "v3": ROOT / "data" / "railway_crossing_stops_v3"}
VARIANTS = [  # as in E19
    ("E8: box, old zone, distance", "box", 0.25, "old", "dist"),
    ("fix 1: cut-off-box rule, old zone", "trunc", None, "old", "dist"),
    ("fix 2a+2b: box, new rail zone, too-close areas", "box", 0.25, "new", "areas"),
    ("1+2: cut-off-box rule, new rail zone, too-close areas", "trunc", None, "new", "areas"),
    ("1+2: mask 1/4, new rail zone, too-close areas", "mask", 0.25, "new", "areas"),
]


def load(ds: Path) -> list[dict]:
    segs = []
    for s in csv.DictReader(open(ds / "annotations" / "segments.csv")):
        sub = s["sublabel"]
        cls = "on" if sub in A.ON else "close" if sub in A.CLOSE_SUB else "safe" if sub in A.SAFE else None
        segs.append({"recording": s["recording"], "cls": cls, "start": float(s["event_start_s"]), "end": float(s["event_end_s"])})
    return segs


def main() -> int:
    recs = sorted(p.stem for p in (A.WORK / "yolo_full").glob("*.json"))
    cl = {r: A.clusters(r, json.loads((A.WORK / "yolo_full" / f"{r}.json").read_text())["frames"]) for r in recs}
    zm = {r: Z.masks(json.loads((Z.Z2 / f"{r}.json").read_text())) for r in recs}
    store = C.collect_masks(recs, cl, zm)
    segs = {k: load(p) for k, p in DATASETS.items()}
    L = ["# Track 1 on v2 vs v3 (v2 + R. Gonzalez's labels)", "",
         "Same alarms as E8 / E19 (continuous 3.8 h). Only the labels change.", "",
         "| | " + " | ".join(DATASETS) + " |", "|---|---|---|"]
    for cls in ("on", "close", "safe", None):
        L.append(f"| segments `{cls or 'not scored'}` | " + " | ".join(str(Counter(s['cls'] for s in v)[cls]) for v in segs.values()) + " |")
    for pol, title in (("on", "On-track policy"), ("merged", "Merged policy (on the tracks OR too close)")):
        L += ["", f"## {title}", "", "| Variant | Data | Recall | False/h | Precision | F1 |", "|---|---|---|---|---|---|"]
        for name, fam, f, zone, rule in VARIANTS:
            al = {}
            for r in recs:
                if zone == "old":
                    rail, dt = A.zone(r)[:2]; appr = None
                else:
                    rail, dt, appr = zm[r]
                ev = []
                for c in cl[r]:
                    if c["dur"] < A.STAT:
                        continue
                    k = C.decide(C.footprint_pixels(c, store, r, fam, f), rail, dt, appr, rule)
                    if k and (pol == "merged" or k == "on"):
                        ev.append((c["start"] + A.STAT, c["last"]))
                al[r] = A.merge(ev)
            for k, v in segs.items():
                a = F1.score(al, v, recs, pol, C.HOURS)
                L.append(f"| {name} | {k} | {a['recall']:.2f} ({a['caught']}/{a['n']}) | {a['false_h']:.1f} | {a['precision']:.2f} | {a['F1']:.2f} |")
    text = "\n".join(L)
    print(text)
    (HERE / "score_v3_results.md").write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
