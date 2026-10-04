"""E10 analysis: VLM prompt variants vs E9.

  A   E9 original prompt, raw frames            B   E9 original prompt, zone highlighted
  T   tight wording, raw frames                 V   per-vehicle box, original definitions
  TV  tight wording + per-vehicle box

    .venv-vlm/bin/python experiments/vlm/analyze_vlm_v2.py
Writes experiments/vlm/vlm_prompt_variants_results.md
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RUN = ROOT / "data" / "vlm_runs" / "Qwen3-VL-8B-Instruct-4bit"
CLS = ["safe", "too_close", "on_track"]
NAMES = {"A": "A: original prompt", "B": "B: original + zone highlighted", "T": "T: tight wording",
         "V": "V: per-vehicle box", "TV": "TV: tight + per-vehicle box"}


def m(t, p) -> dict:
    t, p = np.asarray(t, bool), np.asarray(p, bool)
    tp, fp, fn, tn = (t & p).sum(), (~t & p).sum(), (t & ~p).sum(), (~t & ~p).sum()
    rec, prec = tp / max(1, tp + fn), tp / max(1, tp + fp)
    return {"F1": 2 * rec * prec / max(1e-9, rec + prec), "recall": rec, "precision": prec, "FA": fp / max(1, fp + tn)}


def mcnemar(a, b) -> tuple[int, int, float]:
    a, b = np.asarray(a), np.asarray(b)
    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
    n, k = n01 + n10, min(n01, n10)
    return n01, n10, (min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0)


def main() -> int:
    rows = [json.loads(l) for f in ("results.jsonl", "results_v2.jsonl") if (RUN / f).exists()
            for l in (RUN / f).read_text().splitlines()]
    by = defaultdict(dict)
    for r in rows:
        by[r["segment_id"]][r["condition"]] = r
    conds = [c for c in ("A", "B", "T", "V", "TV") if any(c in v for v in by.values())]
    segs = sorted(k for k, v in by.items() if all(c in v for c in conds))
    info = {k: by[k][conds[0]] for k in segs}
    truth = np.array([info[k]["truth"] for k in segs])
    alarm, on = np.isin(truth, ["on_track", "too_close"]), truth == "on_track"
    pred = {c: np.array([by[k][c]["label"] or "safe" for k in segs]) for c in conds}
    L = ["# E10: VLM prompt variants (Qwen3-VL-8B, zero-shot, local)", "",
         f"Clips with every condition: **{len(segs)}** (on_track {int(on.sum())}, too_close "
         f"{int((truth == 'too_close').sum())}, safe {int((truth == 'safe').sum())}). Same 6 frames per clip for "
         f"all conditions; greedy decoding.", "",
         "## Main comparison", "",
         "| Condition | Merged F1 | Recall | Precision | FA rate | On-track F1 | On-track recall | 3-class acc. | Macro-F1 | Answers (safe / too_close / on_track) | s / clip |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in conds:
        mm, mo = m(alarm, np.isin(pred[c], ["on_track", "too_close"])), m(on, pred[c] == "on_track")
        cnt = Counter(pred[c]); secs = np.mean([by[k][c]["seconds"] for k in segs])
        L.append(f"| {NAMES[c]} | {mm['F1']:.2f} | {mm['recall']:.2f} | {mm['precision']:.2f} | {mm['FA']:.2f} | "
                 f"{mo['F1']:.2f} | {mo['recall']:.2f} | {(pred[c] == truth).mean():.2f} | "
                 f"{f1_score(truth, pred[c], labels=CLS, average='macro'):.2f} | {cnt['safe']} / {cnt['too_close']} / {cnt['on_track']} | {secs:.1f} |")
    base = m(alarm, np.ones(len(segs), bool))
    L += [f"| trivial: always ALARM | {base['F1']:.2f} | 1.00 | {base['precision']:.2f} | 1.00 | — | — | — | — | — | — |", ""]

    L += ["## Paired comparison with A (same clips, exact McNemar test)", "",
          "| Condition | Merged decision: only A right / only it right (p) | 3-class label: only A right / only it right (p) |",
          "|---|---|---|"]
    for c in conds:
        if c == "A":
            continue
        a1, b1, p1 = mcnemar(np.isin(pred["A"], ["on_track", "too_close"]) == alarm, np.isin(pred[c], ["on_track", "too_close"]) == alarm)
        a2, b2, p2 = mcnemar(pred["A"] == truth, pred[c] == truth)
        L.append(f"| {NAMES[c]} | {a1} / {b1} (p = {p1:.3f}) | {a2} / {b2} (p = {p2:.3f}) |")
    L.append("")

    for c in conds:
        L += [f"**Confusion: {NAMES[c]}** (rows = truth)", "", "| truth \\ VLM | safe | too_close | on_track |", "|---|---|---|---|"]
        for tr in CLS:
            cnt = Counter(pred[c][truth == tr])
            L.append(f"| {tr} | {cnt['safe']} | {cnt['too_close']} | {cnt['on_track']} |")
        L.append("")

    # per-vehicle diagnostics
    for c in [c for c in ("V", "TV") if c in conds]:
        boxed = np.array([bool(by[k][c].get("boxed")) for k in segs])
        veh = [by[k][c].get("vehicle") or {} for k in segs]
        on_band = np.array([v.get("footprint_overlap", 0) >= 0.05 for v in veh])
        stat = np.array([bool(v.get("stationary")) for v in veh])
        over = np.array([bool(by[k][c].get("vehicle_over_rails")) for k in segs])
        stopped = np.array([bool(by[k][c].get("stopped_vehicle")) for k in segs])
        L += [f"### {NAMES[c]}: what the model says about the boxed vehicle", "",
              f"- Clips with a boxed vehicle: {boxed.sum()}/{len(segs)} (no YOLO vehicle: whole-scene fallback).",
              f"- Boxed vehicle stood still >= 2 s (YOLO): {stat[boxed].mean():.0%}. The model says `stopped_vehicle` true "
              f"on {stopped[boxed].mean():.0%}. Agreement with YOLO stationarity: {(stopped == stat)[boxed].mean():.0%}.",
              f"- Boxed vehicle's footprint on the rail band (geometry): {on_band[boxed].mean():.0%}. The model says "
              f"`vehicle_over_rails` true on {over[boxed].mean():.0%}. Agreement: {(over == on_band)[boxed].mean():.0%}.",
              ""]
        mm = m(alarm[boxed], np.isin(pred[c][boxed], ["on_track", "too_close"]))
        L.append(f"- Merged F1 on boxed clips only: {mm['F1']:.2f} (recall {mm['recall']:.2f}, FA {mm['FA']:.2f}).")
        L.append("")

    L += ["## By site and condition (merged F1 / FA rate)", "", "| Subset | n | " + " | ".join(conds) + " |",
          "|---|---|" + "---|" * len(conds)]
    groups = [("site 10th", lambda r: r["site"] == "10th"), ("site bicentennial", lambda r: r["site"] == "bicentennial"),
              ("day", lambda r: r["lighting"] == "day"), ("dusk", lambda r: r["lighting"] == "dusk"),
              ("night", lambda r: r["lighting"] == "night"),
              ("storm / camera shake", lambda r: any(x in r["tags"] for x in ("severe_weather", "camera_shake")))]
    for name, f in groups:
        sel = np.array([f(info[k]) for k in segs])
        cells = []
        for c in conds:
            mm = m(alarm[sel], np.isin(pred[c][sel], ["on_track", "too_close"]))
            cells.append(f"{mm['F1']:.2f} / {mm['FA']:.2f}")
        L.append(f"| {name} | {int(sel.sum())} | " + " | ".join(cells) + " |")
    L.append("")

    pf = ROOT / "experiments" / "railwayvids" / "geometry" / "policy_features.json"
    if pf.exists():
        feats = {d["segment_id"]: d for d in json.loads(pf.read_text())}

        def rule_v2(clusters, close=0.75):           # same rule as evaluate_policies.rule_v2 (E6)
            o = max((d for d, ov, _ in clusters if ov >= 0.05), default=0.0)
            n = max((d for d, ov, dist in clusters if ov < 0.05 and dist <= close), default=0.0)
            return o >= 3.0 or n >= 3.0
        sub = [i for i, k in enumerate(segs) if k in feats]
        idx = np.array(sub)
        L += [f"## Reference on the same {len(sub)} clips: YOLO footprint geometry (E6)", "",
              "| Method | Merged F1 | Recall | Precision | FA rate |", "|---|---|---|---|---|"]
        g = m(alarm[idx], np.array([rule_v2(feats[segs[i]]["clusters"]) for i in sub]))
        L.append(f"| YOLO geometry v2 | {g['F1']:.2f} | {g['recall']:.2f} | {g['precision']:.2f} | {g['FA']:.2f} |")
        for c in conds:
            mm = m(alarm[idx], np.isin(pred[c][idx], ["on_track", "too_close"]))
            L.append(f"| VLM {NAMES[c]} | {mm['F1']:.2f} | {mm['recall']:.2f} | {mm['precision']:.2f} | {mm['FA']:.2f} |")
        L.append("")
    text = "\n".join(L)
    print(text)
    (HERE / "vlm_prompt_variants_results.md").write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
