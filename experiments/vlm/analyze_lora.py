"""E12 analysis: LoRA fine-tuned VLM vs the same model zero-shot (identical grid inputs), E9, YOLO geometry.

    .venv-vlm/bin/python experiments/vlm/analyze_lora.py [--tag Qwen3-VL-8B_grid] [--variant B]
Writes experiments/vlm/lora_results.md
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CLS = ["safe", "too_close", "on_track"]


def load(path: Path) -> dict:
    return {r["segment_id"]: r for r in (json.loads(l) for l in path.read_text().splitlines())} if path.exists() else {}


def collect(base: Path, name: str) -> dict:
    out = {}
    for f in sorted(base.glob(f"*/{name}")):
        out.update(load(f))
    return out


def m(truth, pred) -> dict:
    a = np.isin(truth, ["on_track", "too_close"]); p = np.isin(pred, ["on_track", "too_close"])
    tp, fp, fn, tn = (a & p).sum(), (~a & p).sum(), (a & ~p).sum(), (~a & ~p).sum()
    rec, prec = tp / max(1, tp + fn), tp / max(1, tp + fp)
    o, po = truth == "on_track", pred == "on_track"
    on_rec, on_prec = (o & po).sum() / max(1, o.sum()), (o & po).sum() / max(1, po.sum())
    return {"F1": 2 * rec * prec / max(1e-9, rec + prec), "recall": rec, "precision": prec, "FA": fp / max(1, fp + tn),
            "onF1": 2 * on_rec * on_prec / max(1e-9, on_rec + on_prec), "onRec": on_rec,
            "acc": float((pred == truth).mean()), "macroF1": f1_score(truth, pred, labels=CLS, average="macro")}


def mcnemar(a, b):
    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
    n, k = n01 + n10, min(n01, n10)
    return n01, n10, (min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="Qwen3-VL-8B_grid")
    ap.add_argument("--variant", default="B")
    args = ap.parse_args()
    root = ROOT / "data" / "lora" / args.tag
    runs = {"LoRA, 5-fold by recording": collect(root / f"{args.variant}_cv5", "predictions.jsonl"),
            "zero-shot, same grid (5-fold folders)": collect(root / f"{args.variant}_cv5", "predictions_zeroshot.jsonl"),
            "LoRA, train one site / test other": collect(root / f"{args.variant}_site", "predictions.jsonl")}
    e9 = {r["segment_id"]: r for r in (json.loads(l) for l in
          (ROOT / "data" / "vlm_runs" / "Qwen3-VL-8B-Instruct-4bit" / "results.jsonl").read_text().splitlines())
          if r["condition"] == args.variant}
    ref_ids = sorted(runs["LoRA, 5-fold by recording"]) or sorted(e9)
    L = [f"# E12: LoRA fine-tuning ({args.tag}, frames variant {args.variant})", "",
         f"Clips: {len(ref_ids)} with a 5-fold prediction. Every prediction comes from a model that never saw the clip's recording "
         f"(or, for the site split, the clip's site).", "",
         "| System | n | Merged F1 | Recall | Precision | FA rate | On-track F1 | On-track recall | 3-class acc. | Macro-F1 | Answers safe / too_close / on_track |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    preds = {}
    for name, r in list(runs.items()) + [(f"E9 zero-shot, 6 separate frames (condition {args.variant})", e9)]:
        ids = [k for k in ref_ids if k in r]
        if not ids:
            L.append(f"| {name} | 0 | (not run) |||||||||")
            continue
        truth = np.array([r[k]["truth"] for k in ids]); pred = np.array([r[k]["label"] or "safe" for k in ids])
        preds[name] = dict(zip(ids, pred))
        x, c = m(truth, pred), Counter(pred)
        L.append(f"| {name} | {len(ids)} | {x['F1']:.2f} | {x['recall']:.2f} | {x['precision']:.2f} | {x['FA']:.2f} | "
                 f"{x['onF1']:.2f} | {x['onRec']:.2f} | {x['acc']:.2f} | {x['macroF1']:.2f} | {c['safe']} / {c['too_close']} / {c['on_track']} |")
    L.append("")

    lora, zs = preds.get("LoRA, 5-fold by recording"), preds.get("zero-shot, same grid (5-fold folders)")
    truth_all = {k: runs["LoRA, 5-fold by recording"][k]["truth"] for k in ref_ids} if lora else {}
    if lora and zs:
        ids = [k for k in lora if k in zs]
        t = np.array([truth_all[k] for k in ids]); a = np.array([lora[k] for k in ids]); b = np.array([zs[k] for k in ids])
        al = np.isin(t, ["on_track", "too_close"])
        n1, n2, p1 = mcnemar(np.isin(a, ["on_track", "too_close"]) == al, np.isin(b, ["on_track", "too_close"]) == al)
        n3, n4, p2 = mcnemar(a == t, b == t)
        L += ["Paired test, LoRA vs zero-shot on the same grids (exact McNemar):", "",
              f"- merged decision: only LoRA right {n1}, only zero-shot right {n2}, p = {p1:.4f}",
              f"- 3-class label: only LoRA right {n3}, only zero-shot right {n4}, p = {p2:.4f}", ""]
    if lora:
        ids = sorted(lora); t = np.array([truth_all[k] for k in ids]); p = np.array([lora[k] for k in ids])
        L += ["Confusion, LoRA 5-fold (rows = truth):", "", "| truth \\ VLM | safe | too_close | on_track |", "|---|---|---|---|"]
        for tr in CLS:
            c = Counter(p[t == tr]); L.append(f"| {tr} | {c['safe']} | {c['too_close']} | {c['on_track']} |")
        info = {}
        for line in (ROOT / "data" / "vlm_runs" / "Qwen3-VL-8B-Instruct-4bit" / "results.jsonl").read_text().splitlines():
            r = json.loads(line); info[r["segment_id"]] = r
        L += ["", "By site and condition, LoRA 5-fold (merged F1 / FA rate / on-track recall):", "", "| Subset | n | LoRA |", "|---|---|---|"]
        for name, f in [("site 10th", lambda r: r["site"] == "10th"), ("site bicentennial", lambda r: r["site"] == "bicentennial"),
                        ("day", lambda r: r["lighting"] == "day"), ("dusk", lambda r: r["lighting"] == "dusk"),
                        ("night", lambda r: r["lighting"] == "night"),
                        ("storm / camera shake", lambda r: any(x in r["tags"] for x in ("severe_weather", "camera_shake")))]:
            sel = np.array([f(info[k]) for k in ids])
            if sel.sum() >= 3:
                x = m(t[sel], p[sel]); L.append(f"| {name} | {int(sel.sum())} | {x['F1']:.2f} / {x['FA']:.2f} / {x['onRec']:.2f} |")
        L.append("")
        pf = ROOT / "experiments" / "railwayvids" / "geometry" / "policy_features.json"
        if pf.exists():
            feats = {d["segment_id"]: d for d in json.loads(pf.read_text())}
            def geo(cl, close=0.75):
                o = max((d for d, ov, _ in cl if ov >= 0.05), default=0.0)
                n = max((d for d, ov, dist in cl if ov < 0.05 and dist <= close), default=0.0)
                return "on_track" if o >= 3.0 else ("too_close" if n >= 3.0 else "safe")
            sub = [k for k in ids if k in feats]
            ts = np.array([truth_all[k] for k in sub])
            L += [f"Same {len(sub)} clips, YOLO geometry (E6) vs LoRA:", "", "| Method | Merged F1 | Recall | Precision | FA rate | On-track F1 | 3-class acc. |", "|---|---|---|---|---|---|---|"]
            for name, pr in (("YOLO geometry v2", np.array([geo(feats[k]["clusters"]) for k in sub])),
                             ("LoRA VLM (5-fold)", np.array([lora[k] for k in sub]))):
                x = m(ts, pr); L.append(f"| {name} | {x['F1']:.2f} | {x['recall']:.2f} | {x['precision']:.2f} | {x['FA']:.2f} | {x['onF1']:.2f} | {x['acc']:.2f} |")
            L.append("")
    logs = sorted((root / f"{args.variant}_cv5").glob("*/train.log")) + sorted((root / f"{args.variant}_site").glob("*/train.log"))
    if logs:
        L += ["Training (final reported loss, peak memory):", ""]
        for lg in logs:
            txt = re.sub(r"\x1b\[[0-9;]*m", "", lg.read_text())          # strip colour codes
            loss = re.findall(r"Train loss\D*([\d.]+)", txt); mem = re.findall(r"Peak mem ([\d.]+) GB", txt)
            L.append(f"- {lg.parent.parent.name}/{lg.parent.name}: loss {loss[0] if loss else '?'} → {loss[-1] if loss else '?'}, peak {max(map(float, mem)) if mem else '?'} GB")
    text = "\n".join(L)
    print(text)
    (HERE / "lora_results.md").write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
