"""E41: end-to-end test of the best pipeline (pipelines/best/run.py) on all 23 recordings.

  labels    per-second labels for the kNN memory, from dataset v4 clips + the Track 2 truth (as E29): danger = on the
            tracks / too close; safe = clear / normal traffic; else none. 0.5-s grid.        --labels
  memories  leave-one-recording-out: the memory of a recording = the labelled seconds of the other 22 (features from the
            pipeline's own runs).                                                            --memories
  score     python -m pipelines.best.run score per recording with its memory (run by the Colab driver or locally)
  evaluate  Track 1 (merged and on-track) per level and with the CHECK queue; Track 2 coverage and false alert time
            against truth_v1; the VLM step on CHECK items (with / without the flow fact); timings. --evaluate

    .venv-vjepa/bin/python experiments/best_pipeline/evaluate.py --labels
    .venv-vjepa/bin/python experiments/best_pipeline/evaluate.py --memories
    .venv-vjepa/bin/python experiments/best_pipeline/evaluate.py --evaluate
Runs live in data/best_pipeline/runs/<recording>/. Writes experiments/best_pipeline/results.md (or $BEST_RESULTS, with the
title $BEST_TITLE: E43 = the pipeline v2 with the E42 rules, results_v2.md)
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("RCS_DATASET", "railway_crossing_stops_v4")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARGS = list(sys.argv[1:]); sys.argv = [sys.argv[0]]
sys.path.insert(0, str(ROOT / "experiments" / "railwayvids" / "geometry"))
sys.path.insert(0, str(ROOT / "experiments" / "occupancy"))
import error_audit as A  # noqa: E402
import fix1_footprint as F1  # noqa: E402

B = ROOT / "data" / "best_pipeline"; RUNS = B / "runs"; LAB = B / "labels"; MEM = B / "memory"
DS = ROOT / "data" / "railway_crossing_stops_v4"


def cls_of(sub):
    return "on" if sub in A.ON else "close" if sub in A.CLOSE_SUB else "safe" if sub in A.SAFE else None


def recordings():
    return sorted(p.stem for p in (A.WORK / "yolo_full").glob("*.json"))


def segments():
    return [{"recording": s["recording"], "cls": cls_of(s["sublabel"]), "start": float(s["event_start_s"]), "end": float(s["event_end_s"])}
            for s in csv.DictReader(open(DS / "annotations" / "segments.csv"))]


def make_labels() -> int:
    truth = json.loads((ROOT / "data" / "occupancy_gt" / "truth_v1.json").read_text()); segs = segments(); LAB.mkdir(parents=True, exist_ok=True)
    for r in recordings():
        tt = np.array(truth[r]["t"], float); occ = truth[r]["occ"]; ts = np.arange(0, tt.max() + 1, 0.5); lab = []
        for x in ts:
            i = int(np.argmin(np.abs(tt - x))); o = occ[i] if abs(tt[i] - x) <= 0.6 else None
            inside = {s["cls"] for s in segs if s["recording"] == r and s["start"] <= x <= s["end"]} - {None}
            if inside & {"on", "close"} and "safe" in inside:
                lab.append(None)
            elif inside & {"on", "close"}:
                lab.append("danger")
            elif o == 0 or ("safe" in inside and o == 1):
                lab.append("safe")
            else:
                lab.append(None)
        (LAB / f"{r}.json").write_text(json.dumps({"t": ts.round(2).tolist(), "label": lab}))
    print("labels for", len(recordings()), "recordings in", LAB)
    return 0


def make_memories() -> int:
    MEM.mkdir(parents=True, exist_ok=True); recs = [r for r in recordings() if (RUNS / r / "features.npz").exists()]
    for r in recs:
        others = [o for o in recs if o != r]
        subprocess.run([sys.executable, "-m", "pipelines.best.run", "memory", "--runs", *[str(RUNS / o) for o in others],
                        "--labels", *[str(LAB / f"{o}.json") for o in others], "--out", str(MEM / f"{r}.npz")],
                       check=True, cwd=ROOT, env=dict(os.environ, PYTHONPATH=str(ROOT)))
    return 0


def evaluate() -> int:
    import eval_occupancy as E
    segl = segments(); recs = [r for r in recordings() if (RUNS / r / "alarms.json").exists()]
    site_recs = {s: [r for r in recs if r.startswith(s)] for s in ("10th", "bicentennial")}
    hours = sum(float(x["duration_s"]) for x in csv.DictReader(open(DS / "annotations" / "recordings.csv")) if x["recording"] in recs) / 3600
    al = {r: json.loads((RUNS / r / "alarms.json").read_text()) for r in recs}
    qu = {r: json.loads((RUNS / r / "check_queue.json").read_text()) for r in recs}
    L = [os.environ.get("BEST_TITLE", "# E41: the best pipeline end to end (pipelines/best/run.py), all recordings"), "",
         f"{len(recs)} recordings, {hours:.2f} h, v4 labels and Track 2 truth. YOLO11m 960 px 5 fps; hand-drawn zones (E39 rule); "
         "V-JEPA 2 kNN (k=50) with a leave-one-recording-out memory; run on a Colab A100.", "",
         "## Track 1", "", "| Alarms | Policy | Recall | False alarms / h | Precision | 10th: recall / false/h | bicentennial: recall / false/h |",
         "|---|---|---|---|---|---|---|"]
    for name, keep in (("all (HIGH + NORMAL)", lambda x: True), ("HIGH only", lambda x: x["level"] == "HIGH")):
        for pol in ("merged", "on"):
            A_ = {r: A.merge([(x["alarm_at"], x["end"]) for x in al[r] if keep(x) and (pol == "merged" or x["kind"] == "on")]) for r in recs}
            s = F1.score(A_, segl, recs, pol, hours)
            per = {k: F1.score(A_, segl, v, pol, hours * len(v) / len(recs)) for k, v in site_recs.items()}
            L.append(f"| {name} | {pol} | {s['recall']:.2f} ({s['caught']}/{s['n']}) | {s['false_h']:.1f} | {s['precision']:.2f} | "
                     f"{per['10th']['recall']:.2f} / {per['10th']['false_h']:.1f} | {per['bicentennial']['recall']:.2f} / {per['bicentennial']['false_h']:.1f} |")
    pos = [s for s in segl if s["cls"] in ("on", "close") and s["recording"] in recs]
    cb = lambda ivs: {i for i, s in enumerate(pos) if any(A.overlaps(a, b, s["start"], s["end"]) for a, b in ivs[s["recording"]])}
    yolo = cb({r: [(x["alarm_at"], x["end"]) for x in al[r]] for r in recs})

    def queue_line(name, sel):
        ivs = {r: [(q["start"], q["end"]) for q in qu[r] if sel(q)] for r in recs}
        n = sum(len(v) for v in ivs.values()); real = false = 0
        for r in recs:
            for a, b in ivs[r]:
                hit = {s["cls"] for s in segl if s["recording"] == r and A.overlaps(a, b, s["start"], s["end"])} - {None}
                real += bool(hit & {"on", "close"}); false += bool(hit) and not hit & {"on", "close"}
        add = cb(ivs) - yolo
        return f"| {name} | {n / hours:.1f} | {real}/{real + false} | +{len(add)} | {len(yolo | add) / len(pos):.2f} |"
    hi = [x for r in recs for x in al[r] if x["level"] == "HIGH"]; no = [x for r in recs for x in al[r] if x["level"] == "NORMAL"]

    def correct(xs, rr):
        c = n = 0
        for x in xs:
            hit = {s["cls"] for s in segl if s["recording"] == x["_r"] and A.overlaps(x["alarm_at"], x["end"], s["start"], s["end"])} - {None}
            if hit:
                n += 1; c += bool(hit & {"on", "close"})
        return f"{c}/{n}"
    for r in recs:
        for x in al[r]:
            x["_r"] = r
    L += ["", f"Levels: HIGH {len(hi) / hours:.1f}/h, {correct(hi, recs)} correct on labelled clips; NORMAL {len(no) / hours:.1f}/h, "
          f"{correct(no, recs)} correct.", "", "## CHECK queue (items for the operator)", "",
          "| Queue | Items / h | Labelled items that are real | Real events added beyond the alarms | Recall with the queue |", "|---|---|---|---|---|",
          queue_line("all CHECK items", lambda q: True)]
    for key, lab in (("vlm", "kept by the VLM"), ("vlm_flow", "kept by the VLM, flow fact in the prompt")):
        if any(key in q for r in recs for q in qu[r]):
            L.append(queue_line(lab, lambda q, k=key: q.get(k, {}).get("keep", True)))
    # Track 2
    truth = json.loads((ROOT / "data" / "occupancy_gt" / "truth_v1.json").read_text())
    at = ac = ft = fc = secs = 0
    for r in recs:
        t2 = json.loads((RUNS / r / "track2.json").read_text()); ft_ = np.array(t2["t"]); oc = np.array(t2["occupied"], bool)
        ts = np.array(truth[r]["t"], float); y = truth[r]["occ"]
        idx = np.clip(np.searchsorted(ft_, ts), 1, len(ft_) - 1); idx = np.where(np.abs(ft_[idx - 1] - ts) < np.abs(ft_[idx] - ts), idx - 1, idx)
        f = np.where(np.abs(ft_[idx] - ts) <= 0.25, oc[idx], False)
        ya, pa = E.alert_seq(ts, np.array([0 if v is None else v for v in y], bool)), E.alert_seq(ts, f)
        at += (ya & pa).sum(); ac += ya.sum(); ft += (~ya & pa).sum(); fc += (~ya).sum(); secs += len(ts)
    L += ["", "## Track 2", "", f"Alert time covered {at / max(1, ac):.0%}; false alert time {ft / 60 / (secs / 3600):.1f} min per hour "
          f"(YOLO11m box bottoms in the area, >= 3 s, gaps <= 2 s)."]
    tm = [json.loads((RUNS / r / "timing.json").read_text()) for r in recs if (RUNS / r / "timing.json").exists()]
    if tm:
        L += ["", "## Speed (Colab A100)", "", f"Per 10-minute recording: YOLO11m {np.median([x.get('detect_s', np.nan) for x in tm]):.0f} s, "
              f"V-JEPA 2 {np.nanmedian([x.get('vjepa_s', np.nan) for x in tm]):.0f} s (median)."]
    text = "\n".join(L) + "\n"
    p = HERE / os.environ.get("BEST_RESULTS", "results.md"); old = p.read_text() if p.exists() else ""
    notes = "\n## What it shows" + old.split("\n## What it shows", 1)[1] if "\n## What it shows" in old else ""
    p.write_text(text + notes); print(text)
    return 0


if __name__ == "__main__":
    if "--labels" in ARGS:
        raise SystemExit(make_labels())
    if "--memories" in ARGS:
        raise SystemExit(make_memories())
    raise SystemExit(evaluate())
