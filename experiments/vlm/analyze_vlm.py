"""E9 analysis: VLM condition A (raw frames) vs B (danger zone highlighted).

    .venv-vlm/bin/python experiments/vlm/analyze_vlm.py [--model Qwen3-VL-8B-Instruct-4bit]
Writes experiments/vlm/vlm_results_<model>.md
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CLS = ["safe", "too_close", "on_track"]


def metrics(truth_pos, pred_pos, score=None) -> dict:
    t, p = np.asarray(truth_pos, bool), np.asarray(pred_pos, bool)
    tp, fp, fn, tn = (t & p).sum(), (~t & p).sum(), (t & ~p).sum(), (~t & ~p).sum()
    rec, prec = tp / max(1, tp + fn), tp / max(1, tp + fp)
    out = {"n": int(len(t)), "recall": rec, "precision": prec, "F1": 2 * rec * prec / max(1e-9, rec + prec),
           "FA_rate": fp / max(1, fp + tn), "accuracy": (tp + tn) / max(1, len(t))}
    if score is not None and len(set(t)) == 2:
        out["AUC"] = roc_auc_score(t, score)
    return out


def mcnemar(a_correct, b_correct) -> tuple[int, int, float]:
    """Exact two-sided McNemar test on paired correctness."""
    a, b = np.asarray(a_correct), np.asarray(b_correct)
    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())          # A right / B wrong, A wrong / B right
    n = n01 + n10
    k = min(n01, n10)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return n01, n10, p


def fmt(m: dict, keys=("F1", "recall", "precision", "FA_rate", "AUC")) -> str:
    return " | ".join(f"{m[k]:.2f}" if k in m else "—" for k in keys)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen3-VL-8B-Instruct-4bit")
    args = ap.parse_args()
    rows = [json.loads(l) for l in (ROOT / "data" / "vlm_runs" / args.model / "results.jsonl").read_text().splitlines()]
    by = defaultdict(dict)
    for r in rows:
        by[r["segment_id"]][r["condition"]] = r
    pairs = {k: v for k, v in by.items() if "A" in v and "B" in v}
    segs = sorted(pairs)
    info = {k: pairs[k]["A"] for k in segs}
    truth = np.array([info[k]["truth"] for k in segs])
    L = ["# E9 — Zero-shot VLM: raw frames (A) vs danger zone highlighted (B)", "",
         f"Model: `{args.model}` (local, MLX, greedy decoding). Segments with both conditions: **{len(segs)}** "
         f"(on_track {int((truth == 'on_track').sum())}, too_close {int((truth == 'too_close').sum())}, "
         f"safe {int((truth == 'safe').sum())}).", ""]

    pred = {c: np.array([pairs[k][c]["label"] or "safe" for k in segs]) for c in "AB"}
    conf = {c: np.array([float(pairs[k][c].get("confidence") or 0.5) for k in segs]) for c in "AB"}
    fails = {c: sum(pairs[k][c]["label"] is None for k in segs) for c in "AB"}
    secs = {c: np.mean([pairs[k][c]["seconds"] for k in segs]) for c in "AB"}

    def alarm_score(c, positive):
        return np.where(np.isin(pred[c], positive), conf[c], 1 - conf[c])

    L += ["## Main result", "", "| Policy | Condition | F1 | Recall | Precision | False-alarm rate | AUC (confidence) |",
          "|---|---|---|---|---|---|---|"]
    results = {}
    for pol, positive in (("Merged (on track OR too close)", ["on_track", "too_close"]), ("On-track only", ["on_track"])):
        t = np.isin(truth, positive)
        for c, name in (("A", "A — raw frames"), ("B", "B — zone highlighted")):
            m = metrics(t, np.isin(pred[c], positive), alarm_score(c, positive))
            results[(pol, c)] = m
            L.append(f"| {pol} | {name} | {fmt(m)} |")
    t_m = np.isin(truth, ["on_track", "too_close"])
    base = metrics(t_m, np.ones(len(segs), bool))
    L.append(f"| Merged | trivial baseline: always ALARM | {base['F1']:.2f} | {base['recall']:.2f} | "
             f"{base['precision']:.2f} | {base['FA_rate']:.2f} | 0.50 |")
    L += ["", "Answer distribution: " + "; ".join(f"{c}: {dict((str(k), v) for k, v in Counter(pred[c]).items())}" for c in "AB"), "",
          "The model's own sub-answers (fraction of clips where the field is true, and how well it predicts truth):", "",
          "| Condition | `stopped_vehicle` true | its merged F1 | `vehicle_over_rails` true | its on-track recall |",
          "|---|---|---|---|---|"]
    t_on = truth == "on_track"
    for c in "AB":
        sv = np.array([bool(pairs[k][c].get("stopped_vehicle")) for k in segs])
        vo = np.array([bool(pairs[k][c].get("vehicle_over_rails")) for k in segs])
        L.append(f"| {c} | {sv.mean():.0%} | {metrics(t_m, sv)['F1']:.2f} | {vo.mean():.0%} | {vo[t_on].mean():.2f} |")
    L += ["", "3-class (safe / too close / on track):", "",
          "| Condition | Accuracy | Macro-F1 | Unparseable answers | Mean seconds / clip |", "|---|---|---|---|---|"]
    for c in "AB":
        acc = float((pred[c] == truth).mean())
        L.append(f"| {c} | {acc:.2f} | {f1_score(truth, pred[c], labels=CLS, average='macro'):.2f} | {fails[c]} | {secs[c]:.1f} |")

    L += ["", "Confusion matrices (rows = truth, columns = VLM answer):", ""]
    for c in "AB":
        L += [f"**{c}**", "", "| truth \\ VLM | safe | too_close | on_track |", "|---|---|---|---|"]
        for tr in CLS:
            cnt = Counter(pred[c][truth == tr])
            L.append(f"| {tr} | {cnt['safe']} | {cnt['too_close']} | {cnt['on_track']} |")
        L.append("")

    L += ["## Does the highlighted zone help? (paired test on the same clips)", "",
          "| Measure | A right, B wrong | A wrong, B right | McNemar exact p |", "|---|---|---|---|"]
    for name, positive in (("merged alarm decision", ["on_track", "too_close"]), ("on-track decision", ["on_track"])):
        t = np.isin(truth, positive)
        n01, n10, p = mcnemar(np.isin(pred["A"], positive) == t, np.isin(pred["B"], positive) == t)
        L.append(f"| {name} | {n01} | {n10} | {p:.3f} |")
    n01, n10, p = mcnemar(pred["A"] == truth, pred["B"] == truth)
    L.append(f"| 3-class label | {n01} | {n10} | {p:.3f} |")
    agree = float((pred["A"] == pred["B"]).mean())
    L += ["", f"A and B give the same label on {agree:.0%} of clips.", ""]

    # self-consistency of the JSON answer
    L += ["## Answer consistency", "",
          "Label contradicts the model's own fields (e.g. `too_close`/`on_track` with `stopped_vehicle: false`, or "
          "`on_track` with `vehicle_over_rails: false`):", ""]
    for c in "AB":
        bad = sum(((r := pairs[k][c])["label"] in ("on_track", "too_close") and r.get("stopped_vehicle") is False)
                  or (r["label"] == "on_track" and r.get("vehicle_over_rails") is False) for k in segs)
        L.append(f"- {c}: {bad}/{len(segs)} ({bad / len(segs):.0%})")
    L.append("")

    # by condition
    L += ["## By site and condition (merged policy F1 / recall / FA rate)", "",
          "| Subset | n | A | B |", "|---|---|---|---|"]
    t = np.isin(truth, ["on_track", "too_close"])
    groups = [("site 10th", lambda r: r["site"] == "10th"), ("site bicentennial", lambda r: r["site"] == "bicentennial"),
              ("day", lambda r: r["lighting"] == "day"), ("dusk", lambda r: r["lighting"] == "dusk"),
              ("night", lambda r: r["lighting"] == "night"),
              ("storm / camera shake", lambda r: any(x in r["tags"] for x in ("severe_weather", "camera_shake")))]
    for name, f in groups:
        m = np.array([f(info[k]) for k in segs])
        if m.sum() < 3:
            continue
        cells = []
        for c in "AB":
            mm = metrics(t[m], np.isin(pred[c][m], ["on_track", "too_close"]))
            cells.append(f"{mm['F1']:.2f} / {mm['recall']:.2f} / {mm['FA_rate']:.2f}")
        L.append(f"| {name} | {int(m.sum())} | {cells[0]} | {cells[1]} |")
    L.append("")

    # reference: YOLO geometry v2 on the v1 subset (features computed in E6)
    pf = ROOT / "experiments" / "railwayvids" / "geometry" / "policy_features.json"
    if pf.exists():
        def rule_v2(clusters, close):          # same rule as evaluate_policies.rule_v2 (E6)
            on = max((d for d, ov, _ in clusters if ov >= 0.05), default=0.0)
            near = max((d for d, ov, dist in clusters if ov < 0.05 and dist <= close), default=0.0)
            return (on >= 3.0 or near >= 3.0), max(on, near)
        feats = {d["segment_id"]: d for d in json.loads(pf.read_text())}
        sub = [k for k in segs if k in feats]
        if sub:
            idx = np.array([segs.index(k) for k in sub])
            ts = np.isin(truth[idx], ["on_track", "too_close"])
            geo = np.array([rule_v2(feats[k]["clusters"], 0.75)[0] for k in sub])
            L += ["## Reference on the same clips: YOLO footprint geometry (E6, merged policy, close <= 0.75)", "",
                  "| Method | n | F1 | Recall | Precision | FA rate |", "|---|---|---|---|---|---|"]
            for name, p_ in (("YOLO geometry v2", geo), ("VLM A — raw frames", np.isin(pred["A"][idx], ["on_track", "too_close"])),
                             ("VLM B — zone highlighted", np.isin(pred["B"][idx], ["on_track", "too_close"]))):
                m = metrics(ts, p_)
                L.append(f"| {name} | {len(sub)} | {m['F1']:.2f} | {m['recall']:.2f} | {m['precision']:.2f} | {m['FA_rate']:.2f} |")
            L.append("")

    text = "\n".join(L)
    print(text)
    (HERE / f"vlm_results_{args.model}.md").write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
