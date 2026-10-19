"""E31: score David's new pipeline (run_david_v2.py outputs) on both tracks, for both zone variants.

Track 1 (v4 labels): his OCCUPIED_ALERT intervals as alarms, scored as E8 (recall of alarm-worthy clips, false alarms per
hour = alarms overlapping only safe clips), merged and on-track policy. Split by cause (vehicle / debris).
Track 2 (verified truth truth_v1, all 3.8 h): per second, his status at the nearest processed frame.
  occupied = status is not CLEAR; alert = OCCUPIED_ALERT; truth alert = occupied >= 3 s, gaps <= 2 s (as before).
References on the same data: E8 YOLO + geometry (Track 1) and YOLO box bottoms (Track 2).

    .venv-vjepa/bin/python experiments/david_v2/score_david_v2.py
Writes experiments/david_v2/david_v2_results.md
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
sys.path.insert(0, str(ROOT / "experiments" / "occupancy"))
import eval_occupancy as E  # noqa: E402

A = E.A
sys.path.insert(0, str(ROOT / "experiments" / "railwayvids" / "geometry"))
import fix1_footprint as F1  # noqa: E402

DS = ROOT / "data" / "railway_crossing_stops_v4"
D2 = ROOT / "data" / "david_v2"


def cls_of(sub):
    return "on" if sub in A.ON else "close" if sub in A.CLOSE_SUB else "safe" if sub in A.SAFE else None


def main() -> int:
    segl = [{"recording": s["recording"], "cls": cls_of(s["sublabel"]), "start": float(s["event_start_s"]),
             "end": float(s["event_end_s"])} for s in csv.DictReader(open(DS / "annotations" / "segments.csv"))]
    rec_rows = {r["recording"]: r for r in csv.DictReader(open(DS / "annotations" / "recordings.csv"))}
    truth = json.loads((ROOT / "data" / "occupancy_gt" / "truth_v1.json").read_text())
    L = ["# E31: David's new pipeline (commit 2ee9872, default settings) on all recordings", ""]
    # references
    e8 = {}
    for r in rec_rows:
        cl = A.clusters(r, json.loads((A.WORK / "yolo_full" / f"{r}.json").read_text())["frames"])
        e8[r] = {"merged": A.merge([(c["start"] + A.STAT, c["last"]) for c in cl if c["dur"] >= A.STAT and c["kind"]]),
                 "on": A.merge([(c["start"] + A.STAT, c["last"]) for c in cl if c["dur"] >= A.STAT and c["kind"] == "on"])}
    for zone in ("rail", "area"):
        recs = sorted(p.stem for p in (D2 / zone).glob("*.json"))
        if not recs:
            continue
        hours = sum(float(rec_rows[r]["duration_s"]) for r in recs) / 3600
        D = {r: json.loads((D2 / zone / f"{r}.json").read_text()) for r in recs}
        L += [f"## Zone: {'rail zone only' if zone == 'rail' else 'rail zone + too-close areas'} ({len(recs)} recordings, {hours:.2f} h)", "",
              "### Track 1 (v4 labels)", "", "| System | Policy | Recall | False alarms / h | Precision | Alerts / h |", "|---|---|---|---|---|---|"]
        for pol in ("merged", "on"):
            for name, sel in (("David v2, all alerts", None), ("David v2, vehicle alerts only", "vehicle"), ("David v2, debris alerts only", "debris")):
                al = {r: A.merge([(a["start_s"], a["end_s"]) for a in D[r]["alerts"] if sel is None or a["cause"] == sel]) for r in recs}
                s = F1.score(al, segl, recs, pol, hours)
                L.append(f"| {name} | {pol} | {s['recall']:.2f} ({s['caught']}/{s['n']}) | {s['false_h']:.1f} | {s['precision']:.2f} | "
                         f"{sum(map(len, al.values())) / hours:.0f} |")
            s = F1.score({r: e8[r][pol] for r in recs}, segl, recs, pol, hours)
            L.append(f"| E8 YOLO + geometry (reference) | {pol} | {s['recall']:.2f} ({s['caught']}/{s['n']}) | {s['false_h']:.1f} | "
                     f"{s['precision']:.2f} | {sum(len(e8[r][pol]) for r in recs) / hours:.0f} |")
        # Track 2
        tp = fn = fp = tn = cov = tot = fa = n_al = 0; eps = []; secs = 0
        rtp = rfn = rfp = rtn = rcov = rfa = rn_al = 0
        for r in recs:
            fr = np.array([(f[0], f[1]) for f in D[r]["frames"]], dtype=object)
            ft = fr[:, 0].astype(float); st = fr[:, 1]
            t = np.array(truth[r]["t"], float); occ = truth[r]["occ"]
            idx = np.clip(np.searchsorted(ft, t), 0, len(ft) - 1)
            s_now = st[idx]
            pocc = s_now != "CLEAR"; palert = s_now == "OCCUPIED_ALERT"
            known = np.array([v is not None for v in occ]); y = np.array([v or 0 for v in occ], bool)
            tp += (pocc & y & known).sum(); fn += (~pocc & y & known).sum(); fp += (pocc & ~y & known).sum(); tn += (~pocc & ~y & known).sum()
            ya = E.alert_seq(t, y)
            cov += (ya & palert).sum(); tot += ya.sum(); fa += (~ya & palert).sum(); secs += len(t)
            n_al += int((np.diff(np.r_[0, palert.astype(int)]) == 1).sum())
        L += ["", "### Track 2 (verified truth, every second)", "",
              "| System | Occupied seconds found | Clear seconds flagged | Alert time covered | False alert time (min/h) | Alerts / h |",
              "|---|---|---|---|---|---|",
              f"| David v2 (occupied = not CLEAR; alert = OCCUPIED_ALERT) | {tp / (tp + fn):.2f} | {fp / (fp + tn):.0%} | {cov / tot:.0%} | "
              f"{fa / 60 / (secs / 3600):.1f} | {n_al / (secs / 3600):.0f} |",
              "| YOLO11n box bottoms (reference, from E27) | 0.96 | 6% | 97% | 0.7 | 63 |", ""]
    text = "\n".join(L)
    print(text)
    (HERE / "david_v2_results.md").write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
