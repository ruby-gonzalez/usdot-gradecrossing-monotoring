"""Tier 2 #7: several models as confidence levels instead of filters (Track 1, merged policy, v4 labels).

Streams (all scores from data/vjepa_normal/scores, computed without the recording being scored):
  YOLO      E8 alarms (YOLO11n, footprint geometry, 3 s standing still)
  agree     a YOLO alarm during which a second model also says danger (score held 3 s >= its threshold);
            threshold set on one crossing (keeps 95% of the alarm-worthy segments YOLO catches there), tested on the other
            second models: V-JEPA classifier, ResNet-18 clear + traffic bank, either, both
  extra     V-JEPA classifier danger >= 0.5 held 3 s with no YOLO alarm overlapping: possible unknown object / missed vehicle
Levels: HIGH = YOLO + agree; NORMAL = YOLO without agreement; CHECK = extra (no YOLO alarm).
Per level: alarms per hour, precision on labelled clips, real events first caught at that level; cumulative recall.

    .venv-vjepa/bin/python experiments/deployment_tests/confidence_levels.py
Writes experiments/deployment_tests/confidence_levels_results.md
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.argv = [sys.argv[0]]
sys.path.insert(0, str(ROOT / "experiments" / "railwayvids" / "geometry"))
import error_audit as A  # noqa: E402

DS = ROOT / "data" / "railway_crossing_stops_v4"
SC = ROOT / "data" / "vjepa_normal" / "scores"


def cls_of(sub):
    return "on" if sub in A.ON else "close" if sub in A.CLOSE_SUB else "safe" if sub in A.SAFE else None


def main() -> int:
    segl = [{"recording": s["recording"], "cls": cls_of(s["sublabel"]), "start": float(s["event_start_s"]),
             "end": float(s["event_end_s"])} for s in csv.DictReader(open(DS / "annotations" / "segments.csv"))]
    recs = sorted(p.stem for p in SC.glob("*.npz"))
    hours = sum(float(x["duration_s"]) for x in csv.DictReader(open(DS / "annotations" / "recordings.csv"))) / 3600
    S = {r: dict(np.load(SC / f"{r}.npz")) for r in recs}
    e8 = {}
    for r in recs:
        cl = A.clusters(r, json.loads((A.WORK / "yolo_full" / f"{r}.json").read_text())["frames"])
        e8[r] = A.merge([(c["start"] + A.STAT, c["last"]) for c in cl if c["dur"] >= A.STAT and c["kind"]])

    def gval(r, key, a, b):
        t = S[r]["t"]; sel = (t >= a - 1) & (t <= b + 1)
        return float(np.nanmax(S[r][key][sel])) if sel.any() else -np.inf

    def agree_flags(key):
        gv = {r: [gval(r, key, a, b) for a, b in e8[r]] for r in recs}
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
    extra = {}
    for r in recs:
        t = S[r]["t"]; f = S[r]["clf_vjepa_p3"] >= 0.5
        runs, s0 = [], None
        for i, x in enumerate(f):
            if x and s0 is None:
                s0 = i
            if not x and s0 is not None:
                runs.append((float(t[s0]) - 1, float(t[min(i + 1, len(t) - 1)]) + 1)); s0 = None
        if s0 is not None:
            runs.append((float(t[s0]) - 1, float(t[-1]) + 1))
        extra[r] = [ab for ab in A.merge(runs) if not any(A.overlaps(ab[0], ab[1], a, b, 1.0) for a, b in e8[r])]

    def describe(al):
        """alarms per hour, precision on labelled clips, share at unlabelled moments"""
        n = real = false = unl = 0
        for r in recs:
            for a, b in al[r]:
                n += 1
                hit = {s["cls"] for s in segl if s["recording"] == r and A.overlaps(a, b, s["start"], s["end"])} - {None}
                real += bool(hit & {"on", "close"}); false += bool(hit) and not hit & {"on", "close"}; unl += not hit
        return n, real, false, unl

    pos = [s for s in segl if s["cls"] in ("on", "close")]

    def caught_by(al):
        return {i for i, s in enumerate(pos) if any(A.overlaps(a, b, s["start"], s["end"]) for a, b in al[s["recording"]])}

    L = ["# Tier 2 #7: model agreement as confidence levels (Track 1, merged policy, v4 labels)", "",
         f"{len(pos)} alarm-worthy clips; {hours:.2f} h. Precision = alarms on alarm-worthy clips / alarms on any labelled clip.", "",
         "| Second model for HIGH | Level | Alarms / h | Precision | At unlabelled moments | Real events caught (cumulative recall) |",
         "|---|---|---|---|---|---|"]
    variants = {"V-JEPA classifier": vj, "ResNet-18 bank": rn,
                "either (V-JEPA or ResNet)": {r: [a or b for a, b in zip(vj[r], rn[r])] for r in recs},
                "both (V-JEPA and ResNet)": {r: [a and b for a, b in zip(vj[r], rn[r])] for r in recs}}
    for name, fl in variants.items():
        high = {r: [ab for ab, f in zip(e8[r], fl[r]) if f] for r in recs}
        low = {r: [ab for ab, f in zip(e8[r], fl[r]) if not f] for r in recs}
        ch, cl_, ce = caught_by(high), caught_by(low), caught_by(extra)
        cum = set()
        for lvl, al, c in (("HIGH (YOLO + agreement)", high, ch), ("NORMAL (YOLO only)", low, cl_), ("CHECK (V-JEPA only, no YOLO)", extra, ce)):
            n, real, false, unl = describe(al)
            new = c - cum; cum |= c
            L.append(f"| {name} | {lvl} | {n / hours:.1f} | {real / max(1, real + false):.2f} ({real}/{real + false}) | "
                     f"{unl / max(1, n):.0%} | +{len(new)} → {len(cum) / len(pos):.2f} ({len(cum)}/{len(pos)}) |")
    text = "\n".join(L)
    print(text)
    (HERE / f"confidence_levels_results{os.environ.get('RCS_OUT_TAG', '')}.md").write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
