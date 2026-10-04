"""E8 (final): YOLO-only vs V-JEPA + YOLO on the full 3.8 h, scored against ALL labels
(dataset segments + the review of the alarms only YOLO raised).

    .venv-vjepa/bin/python experiments/railwayvids/geometry/yolo_only_final.py
Writes experiments/railwayvids/geometry/yolo_only_final_results.txt
"""

from __future__ import annotations

import collections
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.argv = [sys.argv[0]]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "dataset"))
from derive_labels import sublabel  # noqa: E402
from yolo_only_eval import CLASS3, DS, HOURS, TOL, WORK, events_for, merge, overlaps  # noqa: E402


def main() -> int:
    rev = json.loads((HERE.parent / "dataset" / "reviewer_labels_yolo_only_v1.json").read_text())["labels"]
    cy = {c["id"]: c for c in json.loads((WORK / "review_yolo_only" / "candidates.json").read_text())}
    extra = []
    for x in rev:
        sub = sublabel(x["label"], (x.get("note") or "").lower()) if x["label"] != "unsure" else "unsure"
        extra.append({"recording": x["recording"], "start": cy[x["id"]]["start"], "end": cy[x["id"]]["end"],
                      "cls": CLASS3.get(sub), "sub": sub})
    segs = [{"recording": s["recording"], "start": float(s["event_start_s"]), "end": float(s["event_end_s"]),
             "cls": CLASS3.get(s["sublabel"])} for s in csv.DictReader(open(DS / "annotations" / "segments.csv"))
            if s["source"] != "yolo_scan_review"]          # v2 dataset also holds the YOLO review; use it once
    known = segs + extra
    cands = json.loads((WORK / "review" / "candidates.json").read_text())
    recs = sorted(p.stem for p in (WORK / "yolo_full").glob("*.json"))
    ev = {r: events_for(r) for r in recs}
    lines = [f"YOLO-only review: {len(rev)} alarms -> derived classes {dict(collections.Counter(e['cls'] for e in extra))}",
             f"recordings {len(recs)} ({HOURS:.1f} h); known events: {len(known)}", ""]
    for policy, kinds, posset in (("MERGED: on track OR too close", {"on", "close"}, {"on_track", "too_close"}),
                                  ("ON-TRACK only", {"on"}, {"on_track"})):
        lines.append(f"== {policy}")
        for system in ("YOLO only", "V-JEPA + YOLO"):
            alarms = []
            for r in recs:
                iv = merge([(e["alarm_at"], e["end"]) for e in ev[r] if e["kind"] in kinds])
                if system != "YOLO only":
                    cr = [(c["start"], c["end"]) for c in cands if c["recording"] == r]
                    iv = [x for x in iv if any(overlaps(x[0], x[1], a, b) for a, b in cr)]
                alarms += [(r, a, b) for a, b in iv]
            tp = fp = unk = 0
            for r, a, b in alarms:
                cl = {k["cls"] for k in known if k["recording"] == r and overlaps(a, b, k["start"], k["end"], TOL)}
                if cl & posset:
                    tp += 1
                elif cl - {None}:
                    fp += 1
                else:
                    unk += 1
            pos = [k for k in known if k["cls"] in posset]
            caught = sum(any(r == k["recording"] and overlaps(a, b, k["start"], k["end"], TOL) for r, a, b in alarms)
                         for k in pos)
            lines.append(f"  {system:14s} alarms {len(alarms) / HOURS:5.1f}/h | real {tp / HOURS:5.1f}/h  false "
                         f"{fp / HOURS:4.1f}/h  unlabelled {unk / HOURS:4.1f}/h | precision {tp / max(1, tp + fp):.2f} | "
                         f"recall {caught}/{len(pos)} = {caught / len(pos):.2f}")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    (HERE / "yolo_only_final_results.txt").write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
