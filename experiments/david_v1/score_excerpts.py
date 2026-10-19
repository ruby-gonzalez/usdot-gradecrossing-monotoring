"""Score the David-pipeline excerpt runs (run_david.py): four latch rules vs YOLO geometry (E8), per labelled event.

    .venv-vjepa/bin/python experiments/david_v1/score_excerpts.py
Writes experiments/david_v1/excerpt_results.md
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.argv = [sys.argv[0]]
sys.path.insert(0, str(ROOT / "experiments" / "railwayvids" / "geometry"))
import error_audit as A  # noqa: E402

RULES = {"A_shipped": "A as shipped", "B_off": "B latch off", "C_hold": "C hold until clear", "D_hold_grace": "D hold + grace"}
CLS = lambda sub: "on" if sub in A.ON else "close" if sub in A.CLOSE_SUB else "safe" if sub in A.SAFE else "unscored"


def runs(t, flag):
    iv, s = [], None
    for x, f in zip(t, flag):
        if f and s is None:
            s = x
        if not f and s is not None:
            iv.append((s, x)); s = None
    if s is not None:
        iv.append((s, t[-1]))
    return A.merge(iv)


def main() -> int:
    segs = list(csv.DictReader(open(A.DS / "annotations" / "segments.csv")))
    L = ["# E20 (excerpts): David's two-stage pipeline, four alarm-hold rules", "",
         "COCO YOLO11n (David's fine-tuned weights not available), his default settings (3 s thresholds, 5000 px debris, YOLO "
         "every 5 frames), our E8 zones. Each excerpt is run as its own video, as David's notebook does (MOG2 learns the first "
         "300 frames = 10 s). Alarm = ALARM status; an event counts as caught if an alarm overlaps it (1 s tolerance).", ""]
    tot = {r: {"pos": 0, "caught": 0, "safe": 0, "fa": 0, "unl": 0, "alarm_s": 0.0, "secs": 0.0, "out_s": 0.0} for r in list(RULES) + ["E8"]}
    for f in sorted((ROOT / "data" / "david_eval").glob("*.npz")):
        d = np.load(f); t = d["t"]; rec = f.stem.rsplit("_", 2)[0]; a, b = float(t[0]), float(t[-1])
        ev = [s for s in segs if s["recording"] == rec and float(s["event_end_s"]) >= a + 1 and float(s["event_start_s"]) <= b - 1]
        al = {r: runs(t, d[f"{r}_status"] == 2) for r in RULES}
        cl = A.clusters(rec, [fr for fr in __import__("json").loads((A.WORK / "yolo_full" / f"{rec}.json").read_text())["frames"] if a <= fr["t"] <= b])
        al["E8"] = A.merge([(max(a, c["start"] + A.STAT), c["last"]) for c in cl if c["dur"] >= A.STAT and c["kind"] and c["start"] + A.STAT <= b])
        dur = b - a
        L += [f"## {rec}, {a:.0f}-{b:.0f} s ({dur / 60:.1f} min)", "",
              "| Clip | Label | " + " | ".join(list(RULES.values()) + ["YOLO geometry (E8)"]) + " |", "|---|---|" + "---|" * 5]
        for s in sorted(ev, key=lambda s: float(s["event_start_s"])):
            s0, s1 = float(s["event_start_s"]), float(s["event_end_s"]); c = CLS(s["sublabel"])
            marks = []
            for r in list(RULES) + ["E8"]:
                hit = any(A.overlaps(x, y, s0, s1) for x, y in al[r])
                marks.append(("**caught**" if hit else "missed") if c in ("on", "close") else ("false alarm" if hit else "ok") if c == "safe" else ("alarm" if hit else "-"))
                if c in ("on", "close"):
                    tot[r]["pos"] += 1; tot[r]["caught"] += hit
                elif c == "safe":
                    tot[r]["safe"] += 1; tot[r]["fa"] += hit
            L.append(f"| {s['segment_id']} ({s0:.0f}-{s1:.0f} s) | {s['sublabel']} | " + " | ".join(marks) + " |")
        L += ["", "| Rule | Alarm episodes | Share of time in ALARM | ALARM time outside alarm-worthy events | Started by vehicle / debris |", "|---|---|---|---|---|"]
        for r in list(RULES) + ["E8"]:
            iv = al[r]
            unl = sum(not any(A.overlaps(x, y, float(s["event_start_s"]), float(s["event_end_s"])) for s in ev) for x, y in iv)
            secs = sum(y - x for x, y in iv)
            pos_iv = A.merge([(float(s["event_start_s"]) - 1, float(s["event_end_s"]) + 1) for s in ev if CLS(s["sublabel"]) in ("on", "close")])
            grid = np.arange(a, b, 0.1)
            in_alarm = np.zeros(len(grid), bool); in_pos = np.zeros(len(grid), bool)
            for x, y in iv:
                in_alarm |= (grid >= x) & (grid <= y)
            for x, y in pos_iv:
                in_pos |= (grid >= x) & (grid <= y)
            out_s = float((in_alarm & ~in_pos).sum()) * 0.1
            tot[r]["alarm_s"] += secs; tot[r]["secs"] += dur; tot[r]["unl"] += unl; tot[r]["out_s"] += out_s
            if r in RULES:
                cause = d[f"{r}_cause"]; st = d[f"{r}_status"]
                onset = [i for i in range(1, len(st)) if st[i] == 2 and st[i - 1] != 2]
                v = sum(cause[i] == 1 for i in onset); db = sum(cause[i] == 2 for i in onset)
                cz = f"{v} / {db}"
            else:
                cz = "vehicle only"
            L.append(f"| {RULES.get(r, 'YOLO geometry (E8)')} | {len(iv)} | {secs / dur:.0%} | {out_s:.0f} s ({out_s / dur:.0%} of the excerpt) | {cz} |")
        L.append("")
    L += ["## All four excerpts together", "", "| Rule | Alarm-worthy clips caught | Safe clips with a false alarm | Share of time in ALARM | ALARM time outside alarm-worthy events |",
          "|---|---|---|---|---|"]
    for r in list(RULES) + ["E8"]:
        x = tot[r]
        L.append(f"| {RULES.get(r, 'YOLO geometry (E8)')} | {x['caught']}/{x['pos']} | {x['fa']}/{x['safe']} | {x['alarm_s'] / x['secs']:.0%} | {x['out_s'] / 60:.1f} min ({x['out_s'] / x['secs']:.0%}) |")
    text = "\n".join(L)
    print(text)
    (HERE / A.tagged("excerpt_results.md")).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
