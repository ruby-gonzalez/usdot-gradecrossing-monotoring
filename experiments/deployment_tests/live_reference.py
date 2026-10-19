"""Tier 2 #12: a normal view for V-JEPA 2 / ResNet-18 that could run live (no labels, no future frames).

"Empty" second = no YOLO11n box (any class, conf >= 0.25; E8 detections, 5 fps) touching the area (rail zone +
too-close areas) within +-1 s of the window centre. Normal views (per patch, median of unit features):
  E29 old        40 evenly spaced windows of the same video (uses the future; not live)
  E29 clear      truth-clear seconds of other recordings of the same camera setup (needs labels)
  A auto other   YOLO-empty seconds of other recordings of the same setup (no labels; set up once per camera)
  B rolling      YOLO-empty seconds of the same recording in [t - 300 s, t - 10 s], refreshed every 30 s; until 20 such
                 seconds exist, A is used (counted)
Scored on the v4 labels + Track 2 truth exactly as E29 (per-second classes) and as an E30-style gate on YOLO + geometry.

    .venv-vjepa/bin/python experiments/deployment_tests/live_reference.py
Writes experiments/deployment_tests/live_reference_results.md
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.argv = [sys.argv[0]]
sys.path.insert(0, str(ROOT / "experiments" / "vjepa_normal"))
import analyze as Z  # noqa: E402

Z.V3 = ROOT / "data" / "railway_crossing_stops_v4"          # per-second classes from the v4 labels
A, F1 = Z.A, Z.F1
SC = ROOT / "data" / "vjepa_normal" / "scores"
RNG = np.random.default_rng(3)


def area_mask(rec):
    z = json.loads((ROOT / "data" / "zones_v2" / f"{rec}.json").read_text())
    m = np.zeros((720, 1280), np.uint8)
    cv2.fillPoly(m, [np.round(np.float32(z["rail"])).astype(np.int32)], 1)
    for q in z["approach"]:
        cv2.fillPoly(m, [np.round(np.float32(q)).astype(np.int32)], 1)
    return m


def empty_seconds(rec, t):
    m = area_mask(rec); ii = cv2.integral(m)
    fr = json.loads((A.WORK / "yolo_full" / f"{rec}.json").read_text())["frames"]
    ft = np.array([f["t"] for f in fr])
    busy = np.zeros(len(ft), bool)
    for i, f in enumerate(fr):
        for x1, y1, x2, y2, *_ in f["boxes"]:
            x1, y1 = int(np.clip(x1, 0, 1279)), int(np.clip(y1, 0, 719)); x2, y2 = int(np.clip(x2, x1 + 1, 1280)), int(np.clip(y2, y1 + 1, 720))
            if ii[y2, x2] - ii[y1, x2] - ii[y2, x1] + ii[y1, x1] > 0:
                busy[i] = True; break
    out = np.zeros(len(t), bool)
    for k, x in enumerate(t):
        sel = np.abs(ft - x) <= 1.0
        out[k] = sel.any() and not busy[sel].any()
    return out


def med_ref(feats_list):
    return Z.unit(np.median(np.concatenate(feats_list), axis=0))


def main() -> int:
    data, segs, recs = Z.load()
    for r in recs:
        data[r]["empty"] = empty_seconds(r, data[r]["t"])
    sc = {r: dict(np.load(SC / f"{r}.npz")) for r in recs}
    L = ["# Tier 2 #12: a live-capable normal view for V-JEPA 2 and ResNet-18 (v4 labels)", "",
         "Empty = no YOLO box touching the rail zone or too-close areas within +-1 s. Share of seconds that are empty: " +
         ", ".join(f"{s} {np.mean(np.concatenate([data[r]['empty'] for r in recs if data[r]['setup'] == s])):.0%}"
                   for s in sorted({data[r]['setup'] for r in recs})) + ".", ""]
    # how good is "YOLO-empty" as "clear"? (against the Track 2 truth)
    lab = np.concatenate([data[r]["lab"] for r in recs]); emp = np.concatenate([data[r]["empty"] for r in recs])
    known = np.isin(lab, Z.CLASSES)
    L.append(f"YOLO-empty seconds that the truth calls clear: {np.mean(lab[known & emp] == 'clear'):.0%} "
             f"(of labelled seconds; the rest are traffic / too close / on the tracks).")
    L.append("")
    out = {}
    for m in ("vjepa", "resnet"):
        name = {"vjepa": "V-JEPA 2", "resnet": "ResNet-18"}[m]
        per = {"A": {}, "B": {}}
        fallback = 0; total = 0
        for r in recs:
            D = data[r]
            other = defaultdict(list)
            for o, E in data.items():
                if o == r or E["setup"] != D["setup"]:
                    continue
                idx = np.where(E["empty"])[0]
                idx = RNG.choice(idx, min(120, len(idx)), replace=False) if len(idx) else idx
                for j, p in enumerate(E["pos"]):
                    other[p].append(E[m][idx, j])
            refA = {p: med_ref(v) for p, v in other.items()}
            per["A"][r] = Z.dist_to(D, m, refA)
            dB = np.full(D[m].shape[:2], np.nan, np.float32)
            t = D["t"]; emp = D["empty"]; cur, cur_t = None, -1e9
            for k, x in enumerate(t):
                if cur is None or x - cur_t >= 30:
                    idx = np.where(emp & (t >= x - 300) & (t <= x - 10))[0]
                    if len(idx) >= 20:
                        cur = {p: Z.unit(np.median(D[m][idx, j], axis=0)) for j, p in enumerate(D["pos"])}
                    else:
                        cur = None
                    cur_t = x
                ref = cur if cur is not None else refA
                fallback += cur is None; total += 1
                f = D[m][k]
                for j, p in enumerate(D["pos"]):
                    if p in ref:
                        dB[k, j] = 1 - f[j] @ ref[p]
            per["B"][r] = dB
        L += [f"## {name}", "", f"Rolling view (B) fell back to A on {fallback / total:.0%} of seconds (start of a recording).", "",
              "| Normal view | Needs | AUC danger vs normal traffic | AUC danger vs clear | AUC traffic vs clear | Gate: recall · false/h (cross-site) |",
              "|---|---|---|---|---|---|"]
        series = {"E29 old (40 moments, same video)": {r: (np.nanmax(Z.dist_to(data[r], m, Z.ref_old(data[r], m)), 1), sc[r][f"old_{m}_p3"]) for r in recs},
                  "E29 clear (truth-clear, other recordings)": {r: (sc[r][f"clear_{m}"], sc[r][f"clear_{m}_p3"]) for r in recs},
                  "A auto: YOLO-empty, other recordings": {r: (np.nanmax(per["A"][r], 1), Z.persist(per["A"][r])) for r in recs},
                  "B rolling: YOLO-empty, same recording, past 5 min": {r: (np.nanmax(per["B"][r], 1), Z.persist(per["B"][r])) for r in recs}}
        needs = {"E29 old (40 moments, same video)": "future frames", "E29 clear (truth-clear, other recordings)": "labels",
                 "A auto: YOLO-empty, other recordings": "earlier footage of the camera", "B rolling: YOLO-empty, same recording, past 5 min": "nothing (live)"}
        for k, s in series.items():
            v = {c: np.concatenate([s[r][0][data[r]["lab"] == c] for r in recs]) for c in Z.CLASSES}
            dang = np.r_[v["close"], v["on"]]
            g = gate({r: s[r][1] for r in recs}, data, segs, recs)
            L.append(f"| {k} | {needs[k]} | {Z.auc(dang, v['traffic']):.2f} | {Z.auc(dang, v['clear']):.2f} | "
                     f"{Z.auc(v['traffic'], v['clear']):.2f} | {g} |")
        L.append("")
    L.append("Gate = keep a YOLO + geometry alarm only if the score held 3 s reaches the threshold during it; threshold keeps 95% "
             "of the alarm-worthy segments YOLO catches on one crossing, tested on the other. YOLO alone on v4: 0.90 · 2.1/h.")
    text = "\n".join(L)
    print(text)
    (HERE / "live_reference_results.md").write_text(text + "\n")
    return 0


def gate(score, data, segs, recs):
    segl = [{"recording": r, "cls": c, "start": a, "end": b} for r in recs for a, b, c in segs[r]]
    e8 = {}
    for r in recs:
        cl = A.clusters(r, json.loads((A.WORK / "yolo_full" / f"{r}.json").read_text())["frames"])
        e8[r] = A.merge([(c["start"] + A.STAT, c["last"]) for c in cl if c["dur"] >= A.STAT and c["kind"]])
    gv = {r: [float(np.nanmax(score[r][(data[r]["t"] >= a - 1) & (data[r]["t"] <= b + 1)])) if ((data[r]["t"] >= a - 1) & (data[r]["t"] <= b + 1)).any() else np.inf
              for a, b in e8[r]] for r in recs}
    kept = {}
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
                kept[r] = [ab for ab, g in zip(e8[r], gv[r]) if g >= thr]
    s = F1.score(kept, segl, recs, "merged", Z.HOURS)
    return f"{s['recall']:.2f} · {s['false_h']:.1f}"


if __name__ == "__main__":
    raise SystemExit(main())
