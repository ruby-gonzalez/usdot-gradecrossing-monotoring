"""E21 analysis: richer VLM inputs (BX, CR, CRBX, FACT, SUBQ) vs E9/E10 and YOLO geometry, same clips.

    .venv-vlm/bin/python experiments/vlm/analyze_vlm_v3.py [--file results_v3.jsonl]
Writes experiments/vlm/vlm_richer_inputs_results.md
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = ROOT / "data" / "vlm_runs" / "Qwen3-VL-8B-Instruct-4bit"
CLS = ["safe", "too_close", "on_track"]
NAMES = {"A": "E9 A: raw frames", "B": "E9 B: zone shaded red", "V": "E10 V: vehicle 1 boxed",
         "BX": "BX: all vehicles boxed + coordinates", "CR": "CR: close-up crops", "CRBX": "CRBX: crops + boxes + coordinates",
         "FACT": "FACT: our measurements in the prompt", "SUBQ": "SUBQ: three yes/no questions, fixed rule"}


def m(t, p):
    t, p = np.asarray(t, bool), np.asarray(p, bool)
    tp, fp, fn, tn = (t & p).sum(), (~t & p).sum(), (t & ~p).sum(), (~t & ~p).sum()
    rec, prec = tp / max(1, tp + fn), tp / max(1, tp + fp)
    return {"F1": 2 * rec * prec / max(1e-9, rec + prec), "recall": rec, "precision": prec, "FA": fp / max(1, fp + tn)}


def yes(v):
    return v is True or (isinstance(v, str) and v.lower() in ("true", "yes"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="results_v3.jsonl")
    args = ap.parse_args()
    rows = [json.loads(l) for f in ("results.jsonl", "results_v2.jsonl", args.file) if (RUN / f).exists()
            for l in (RUN / f).read_text().splitlines()]
    by = {}
    for r in rows:
        by.setdefault(r["segment_id"], {})[r["condition"]] = r
    new = [c for c in ("BX", "CR", "CRBX", "FACT", "SUBQ") if any(c in v for v in by.values())]
    conds = [c for c in ("A", "B", "V") if any(c in v for v in by.values())] + new
    segs = sorted(k for k, v in by.items() if all(c in v for c in new))
    truth = np.array([by[k][new[0]]["truth"] for k in segs])
    alarm, on = np.isin(truth, ["on_track", "too_close"]), truth == "on_track"
    pred = {c: np.array([by[k][c].get("label") or "safe" for k in segs]) for c in conds}
    L = ["# E21: VLM with richer inputs (Qwen3-VL-8B, local, zero-shot)", "",
         f"Clips with every new condition: **{len(segs)}** (on_track {int(on.sum())}, too_close {int((truth == 'too_close').sum())}, "
         f"safe {int((truth == 'safe').sum())}). Same 6 frame times as E9/E10, times given in the prompt.", "",
         "| Condition | Merged F1 | Recall | Precision | FA rate | On-track F1 | On-track recall | 3-class acc. | Macro-F1 | Answers safe / too_close / on_track |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for c in conds:
        mm, mo = m(alarm, np.isin(pred[c], ["on_track", "too_close"])), m(on, pred[c] == "on_track")
        n = Counter(pred[c])
        L.append(f"| {NAMES[c]} | {mm['F1']:.2f} | {mm['recall']:.2f} | {mm['precision']:.2f} | {mm['FA']:.2f} | {mo['F1']:.2f} | "
                 f"{mo['recall']:.2f} | {(pred[c] == truth).mean():.2f} | {f1_score(truth, pred[c], labels=CLS, average='macro'):.2f} | "
                 f"{n['safe']} / {n['too_close']} / {n['on_track']} |")
    base = m(alarm, np.ones(len(segs), bool))
    L.append(f"| always ALARM (trivial) | {base['F1']:.2f} | 1.00 | {base['precision']:.2f} | 1.00 | — | — | — | — | — |")
    # geometry reference on the same clips: the vehicle-1 facts given to FACT
    geo = []
    for k in segs:
        v = by[k]["FACT"].get("vehicle1") if "FACT" in by[k] else None
        geo.append("safe" if not v or v["stationary_s"] < 3 else ("on_track" if v["overlap"] >= 0.05 else "too_close" if v["dist"] <= 0.75 else "safe"))
    geo = np.array(geo)
    mg, mgo = m(alarm, np.isin(geo, ["on_track", "too_close"])), m(on, geo == "on_track")
    L.append(f"| *geometry verdict given to FACT (vehicle 1 only)* | {mg['F1']:.2f} | {mg['recall']:.2f} | {mg['precision']:.2f} | {mg['FA']:.2f} | "
             f"{mgo['F1']:.2f} | {mgo['recall']:.2f} | {(geo == truth).mean():.2f} | {f1_score(truth, geo, labels=CLS, average='macro'):.2f} | — |")
    L.append("")
    if "FACT" in pred:
        f = pred["FACT"]
        ga, fa = np.isin(geo, ["on_track", "too_close"]) == alarm, np.isin(f, ["on_track", "too_close"]) == alarm
        agree = np.array([yes(by[k]["FACT"].get("agree_with_system")) for k in segs])
        L += ["## FACT: does the VLM correct the geometry, or break it?", "",
              f"- The VLM said it agrees with the system on {agree.mean():.0%} of clips; its label equals the geometry verdict on {(f == geo).mean():.0%}.",
              f"- Alarm decision (merged policy): geometry right on {ga.sum()}, VLM right on {fa.sum()} of {len(segs)}.",
              f"- Where the geometry was **wrong** ({(~ga).sum()} clips) the VLM fixed {(~ga & fa).sum()}; where it was **right** ({ga.sum()}) the VLM broke {(ga & ~fa).sum()}.",
              f"- 3-class: geometry {(geo == truth).mean():.2f}, VLM {(f == truth).mean():.2f}; fixed {((geo != truth) & (f == truth)).sum()}, broke {((geo == truth) & (f != truth)).sum()}.", ""]
    if "SUBQ" in pred:
        R = [by[k]["SUBQ"] for k in segs]
        moves = np.array([yes(r.get("moves")) for r in R]); over = np.array([yes(r.get("over_rail")) for r in R])
        past = np.array([yes(r.get("past_stop_line")) for r in R])
        stat = np.array([(r.get("vehicle1") or {}).get("stationary_s", 0) >= 3 for r in R])
        L += ["## SUBQ: each yes/no question against what it should be", "",
              "| Question | Says yes | Should be yes (reference) | Agreement with the reference |", "|---|---|---|---|",
              f"| Does vehicle 1 move? | {moves.mean():.0%} | {(~stat).mean():.0%} (YOLO: not standing still >= 3 s) | {(moves == ~stat).mean():.0%} |",
              f"| Any part over a rail? | {over.mean():.0%} | {on.mean():.0%} (label on_track) | {(over == on).mean():.0%} |",
              f"| Past the stop line? | {past.mean():.0%} | {alarm.mean():.0%} (label on_track or too_close) | {(past == alarm).mean():.0%} |", ""]
    secs = {c: np.mean([by[k][c]["seconds"] for k in segs if "seconds" in by[k][c]]) for c in new}
    L += ["Model time per clip: " + ", ".join(f"{c} {v:.1f} s" for c, v in secs.items()), ""]
    text = "\n".join(L)
    print(text)
    (HERE / "vlm_richer_inputs_results.md").write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
