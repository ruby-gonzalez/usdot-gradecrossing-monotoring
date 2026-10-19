"""E30: the E29 scores (labelled normal) as (A) a gate on YOLO + geometry alarms, and (B) a finder of new events to label.

A  GATE      E8 alarms (YOLO11n, footprint geometry, 3 s standing still; merged policy), scored on the v3 labels.
             An alarm is kept if the gate score held for 3 s (scores.py, *_p3) reaches the threshold anywhere in
             [alarm start - 1 s, alarm end + 1 s]. Threshold set on one crossing (keep 95% of the alarm-worthy segments
             E8 catches there), applied to the other. Gates: old / clear / bank distance and the classifier, V-JEPA and ResNet-18.
B  DISCOVER  stretches where the V-JEPA classifier (leave-one-recording-out) holds danger probability >= 0.5 for 3 s,
             gaps <= 2 s merged, that overlap no labelled v3 segment (+-1 s). Checked against the Track 2 truth (is the
             area occupied?) and E8 (did YOLO also alarm?). Precision is estimated on the labelled stretches.
             The new ones go to a review page (same UI as before).

    .venv-vjepa/bin/python experiments/vjepa_normal/gate_discover.py
    RCS_DATASET=railway_crossing_stops_v4 RCS_TAG=_v4 ... gate_discover.py --gate-only     # gate test on other labels
Writes experiments/vjepa_normal/e30_results.md, docs/lab_meeting/figs/e30_gate.png,
       data/railwayvids_work/review_vjepa_e30/ (review page)
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.argv_saved = list(sys.argv); sys.argv = [sys.argv[0]]
sys.path.insert(0, str(ROOT / "experiments" / "railwayvids" / "geometry"))
sys.path.insert(0, str(ROOT / "experiments" / "railwayvids" / "dataset"))
import error_audit as A  # noqa: E402
import fix1_footprint as F1  # noqa: E402

SC = ROOT / "data" / "vjepa_normal" / "scores"
import os  # noqa: E402
V3 = ROOT / "data" / os.environ.get("RCS_DATASET", "railway_crossing_stops_v3")
TAG = os.environ.get("RCS_TAG", "")
GATE_ONLY = "--gate-only" in sys.argv_saved      # skip discovery (keeps the E30 review page as labelled)
GATES = [(f"{k}_{m}_p3", f"{lab} ({mn})") for m, mn in (("vjepa", "V-JEPA"), ("resnet", "ResNet-18"))
         for k, lab in (("old", "old normal"), ("clear", "clear normal"), ("bank", "clear + traffic bank"), ("clf", "classifier"))]


def cls_of(sub):
    return "on" if sub in A.ON else "close" if sub in A.CLOSE_SUB else "safe" if sub in A.SAFE else None


def main() -> int:
    recs = sorted(p.stem for p in SC.glob("*.npz"))
    S = {r: dict(np.load(SC / f"{r}.npz")) for r in recs}
    rows = list(csv.DictReader(open(V3 / "annotations" / "segments.csv")))
    segl = [{"recording": s["recording"], "cls": cls_of(s["sublabel"]), "start": float(s["event_start_s"]),
             "end": float(s["event_end_s"])} for s in rows]
    hours = {r: len(S[r]["t"]) / 3600 for r in recs}
    site = {r: r.split("_")[0] for r in recs}
    cl = {r: A.clusters(r, json.loads((A.WORK / "yolo_full" / f"{r}.json").read_text())["frames"]) for r in recs}
    e8 = {r: A.merge([(c["start"] + A.STAT, c["last"]) for c in cl[r] if c["dur"] >= A.STAT and c["kind"]]) for r in recs}

    def score(al, rs):
        return F1.score(al, segl, rs, "merged", sum(hours[r] for r in rs))

    def gval(r, key, a, b):
        t = S[r]["t"]; sel = (t >= a - 1) & (t <= b + 1)
        return float(np.nanmax(S[r][key][sel])) if sel.any() else np.inf

    L = ["# E30: the labelled-normal scores as a gate on YOLO + geometry, and as a finder of new events", "",
         f"Labels: `{V3.name}`.", ""]
    base = score(e8, recs)
    L += [f"YOLO + geometry (E8 rule) alone, {V3.name}: recall {base['recall']:.2f} ({base['caught']}/{base['n']}), "
          f"{base['false_h']:.1f} false alarms/h, precision {base['precision']:.2f}.", "",
          "## A. Gate: keep a YOLO alarm only if the score agrees", "",
          "Threshold set on one crossing (keeps 95% of the alarm-worthy segments YOLO catches there), applied to the other; "
          "both test crossings added up.", "",
          "| Gate | Recall | False alarms / h | Precision | Alarms removed |", "|---|---|---|---|---|",
          f"| none (YOLO + geometry) | {base['recall']:.2f} ({base['caught']}/{base['n']}) | {base['false_h']:.1f} | {base['precision']:.2f} | 0 |"]
    curves = {}
    for key, name in GATES:
        gv = {r: [gval(r, key, a, b) for a, b in e8[r]] for r in recs}
        kept_all = {}
        for tune, test in (("10th", "bicentennial"), ("bicentennial", "10th")):
            caught = []
            for s in segl:
                if site[s["recording"]] != tune or s["cls"] not in ("on", "close"):
                    continue
                hits = [g for (a, b), g in zip(e8[s["recording"]], gv[s["recording"]]) if A.overlaps(a, b, s["start"], s["end"])]
                if hits:
                    caught.append(max(hits))
            thr = float(np.quantile(caught, 0.05))
            for r in recs:
                if site[r] == test:
                    kept_all[r] = [ab for ab, g in zip(e8[r], gv[r]) if g >= thr]
        s = score(kept_all, recs)
        removed = sum(len(e8[r]) - len(kept_all[r]) for r in recs)
        L.append(f"| {name} | {s['recall']:.2f} ({s['caught']}/{s['n']}) | {s['false_h']:.1f} | {s['precision']:.2f} | "
                 f"{removed} of {sum(len(e8[r]) for r in recs)} |")
        allg = np.concatenate([gv[r] for r in recs]); allg = allg[np.isfinite(allg)]
        pts = []
        for thr in np.unique(np.quantile(allg, np.linspace(0, 0.9, 46))):
            k = {r: [ab for ab, g in zip(e8[r], gv[r]) if g >= thr] for r in recs}
            ss = score(k, recs); pts.append((ss["false_h"], ss["recall"]))
        curves[name] = pts
    L += ["", "For comparison on the old v2 labels (E8): the old V-JEPA gate gave recall 0.84 at 1.3 false alarms/h "
          "(YOLO alone 0.93 at 5.3).", ""]

    if GATE_ONLY:
        text = "\n".join(L)
        print(text)
        (HERE / f"e30_results{TAG}.md").write_text(text + "\n")
        plot(curves, base)
        return 0
    # ---------------------------------------------------------------- B. discovery
    from make_unlabelled_review import build, patch_for
    sys.path.insert(0, str(ROOT / "experiments" / "railwayvids"))
    import make_review as MR
    truth = json.loads((ROOT / "data" / "occupancy_gt" / "truth_v1.json").read_text())
    key = "clf_vjepa_p3"
    stretches = []
    for r in recs:
        t = S[r]["t"]; f = S[r][key] >= 0.5
        runs, s0 = [], None
        for i, x in enumerate(f):
            if x and s0 is None:
                s0 = i
            if not x and s0 is not None:
                runs.append((s0, i - 1)); s0 = None
        if s0 is not None:
            runs.append((s0, len(f) - 1))
        merged = []
        for a, b in runs:
            if merged and t[a] - t[merged[-1][1]] <= 2.5:
                merged[-1] = (merged[-1][0], b)
            else:
                merged.append((a, b))
        tt = np.array(truth[r]["t"], float); occ = truth[r]["occ"]
        for a, b in merged:
            ta, tb = float(t[a]) - 1, float(t[min(b + 2, len(t) - 1)]) + 1
            hit = {s["cls"] for s in segl if s["recording"] == r and A.overlaps(ta, tb, s["start"], s["end"])}
            sel = (tt >= ta) & (tt <= tb)
            o = [occ[i] for i in np.where(sel)[0] if occ[i] is not None]
            stretches.append({"recording": r, "start": round(ta, 1), "end": round(tb, 1), "peak": float(S[r][key][a:b + 1].max()),
                              "labelled": sorted(x for x in hit if x), "occupied": float(np.mean(o)) if o else None,
                              "yolo": any(A.overlaps(x, y, ta, tb, 0) for x, y in e8[r])})
    lab = [x for x in stretches if x["labelled"]]
    new = [x for x in stretches if not x["labelled"]]
    dang = sum(1 for x in lab if set(x["labelled"]) & {"on", "close"})
    total_new_min = sum(x["end"] - x["start"] for x in new) / 60
    occ_new = [x["occupied"] for x in new if x["occupied"] is not None]
    L += ["## B. Can V-JEPA find new events to label?", "",
          f"Stretches where the V-JEPA classifier (trained without that recording) holds danger >= 0.5 for 3 s: **{len(stretches)}**.",
          f"- {len(lab)} overlap labelled segments: {dang} of them ({dang / max(1, len(lab)):.0%}) overlap a too-close / on-the-tracks "
          f"segment; the rest only safe segments. This is the expected precision of the new ones, if they are like the labelled ones.",
          f"- **{len(new)} overlap no labelled segment** ({total_new_min:.0f} min in total): new candidates. "
          f"Area occupied (Track 2 truth) in {np.mean(np.array(occ_new) >= 0.5):.0%} of them; "
          f"YOLO + geometry also alarmed in {np.mean([x['yolo'] for x in new]):.0%}.",
          f"- By site: " + ", ".join(f"{k} {v}" for k, v in Counter(x['recording'].split('_')[0] for x in new).items()) + ".", ""]
    # review page
    new.sort(key=lambda x: (-x["peak"], x["recording"], x["start"]))
    for x in new:
        x["dur"] = x["end"] - x["start"]
    cands = []
    for k, x in enumerate(new, 1):
        r = x["recording"]; s_, name = r.split("_", 1)
        cands.append({"id": f"j{k:03d}", "recording": r, "start": x["start"], "end": x["end"], "peak": round(x["peak"], 2),
                      "src": ("V-JEPA + YOLO" if x["yolo"] else "V-JEPA only") + f", danger {x['peak']:.2f}",
                      "patch": patch_for(r, x["start"], x["end"], cl[r]), "known": None, "known_clip": None,
                      "lighting": MR.lighting(r), "video": f"../../railwayvids/{s_}/unclipped/{name}.MP4"})
    out = A.WORK / "review_vjepa_e30"
    build(out, cands, "railwayvids-review-vjepa-e30-v1", "vjepa_e30_review_labels.json",
          "New moments found by <b>V-JEPA with a labelled normal</b> (E30): its classifier says \"danger\" for at least 3 s, and "
          "nothing here is in the dataset yet. Highest scores first; \"V-JEPA only\" means YOLO + geometry did not alarm. "
          "Label as before: <kbd>1</kbd> stopped on tracks &gt; 3 s, <kbd>2</kbd> stopped near, not on (add a note: past / behind "
          "the stop line), <kbd>3</kbd> moving / no stop, <kbd>4</kbd> unsure; please note debris, people or glare. "
          "<kbd>Space</kbd> plays the snippet. Answers stay in this browser; <b>Save labels</b> when done.")
    json.dump(new, open(out / "stretches.json", "w"), indent=1)
    L += [f"Review page: `{out.relative_to(ROOT)}/index.html` ({len(cands)} items).", ""]
    text = "\n".join(L)
    print(text)
    (HERE / "e30_results.md").write_text(text + "\n")
    plot(curves, base)
    return 0


def plot(curves, base):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    cols = {"old normal": "#8a94a6", "clear normal": "#3d6e9e", "clear + traffic bank": "#2a7f62", "classifier": "#c0392b"}
    for ax, mn in zip(axs, ("V-JEPA", "ResNet-18")):
        for name, pts in curves.items():
            if mn not in name:
                continue
            k = name.split(" (")[0]
            x, y = zip(*sorted(pts))
            ax.plot(x, y, "-o", ms=3, color=cols[k], label=k)
        ax.scatter([base["false_h"]], [base["recall"]], marker="*", s=220, color="#e07a1f", zorder=5, label="YOLO + geometry alone")
        ax.set_title(f"{mn} as a gate on YOLO + geometry alarms", loc="left", fontsize=12)
        ax.set_xlabel("false alarms per hour"); ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_ylabel("share of real events caught (v3 labels)")
    axs[0].legend(frameon=False, fontsize=9.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "lab_meeting" / "figs" / f"e30_gate{TAG}.png", dpi=180, facecolor="white")
    print("wrote e30_gate.png")


if __name__ == "__main__":
    raise SystemExit(main())
