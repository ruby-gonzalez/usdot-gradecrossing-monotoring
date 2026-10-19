"""E14 evaluation: each change detector in V-JEPA's slot, with identical candidates and scoring.

Per method (scores from extract.py; V-JEPA from data/railwayvids_work/scan):
  persistence score per window = max over danger-zone patches of the minimum over 3 consecutive windows
  candidates = pipelines.common.vjepa.persistence_candidates (same rule, merge gap 2) at a threshold
A  clip separability: clip score = max persistence score during the event; AUC on the scored clips
   of railway_crossing_stops_v2 (alarm-worthy vs safe, on-track vs safe, on-track vs too-close)
A2 continuous: recall of the labelled alarm-worthy events vs candidates per hour (threshold sweep)
B  gate in front of YOLO geometry (E8): a YOLO alarm (merged policy) is kept only if it overlaps a
   candidate; recall vs false alarms per hour; and a threshold chosen on one site applied to the other

    .venv-vjepa/bin/python experiments/anomaly/evaluate.py --methods vjepa pixel [--recordings ...]
Writes experiments/anomaly/results_<methods>.md and curves_<methods>.png
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from pipelines.common.geometry import Zone  # noqa: E402
from pipelines.common.vjepa import persistence_candidates, zone_grid  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dsconfig import DS as _DS, TAG as _TAG, tagged  # noqa: E402
DS = _DS
WORK = ROOT / "data" / "railwayvids_work"
ON = {"on_track_full", "on_track_partial", "on_track_slow_long"}
CLOSE = {"near_foul_zone", "near_exit_side"}
SAFE = {"near_behind_stop_line", "moving_normal", "moving_slow_or_brief_stop", "moving_cross_road"}
NAMES = {"vjepa": "V-JEPA 2 (E5/E8)", "pixel": "1 Pixel difference", "occupancy": "2 Occupancy monitor (dwell timers)", "occupancy_changed": "2a Occupancy monitor, raw changed cells",
         "dualbg": "3 Dual background (static objects)", "subsense": "4 SuBSENSE foreground",
         "handcrafted": "5 Hand-crafted patch features", "resnet_cos": "6a ResNet-18 features (ImageNet)", "dino_cos": "6b DINOv2-small features", "patchcore": "7a PatchCore (ResNet-18)", "dino_patchcore": "7a2 PatchCore (DINOv2)", "padim": "7b PaDiM (ResNet-18)"}
VJEPA_THR = 0.25


def overlaps(a0, a1, b0, b1, tol=1.0):
    return a0 <= b1 + tol and b0 <= a1 + tol


def merge(iv):
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1] + 1.0:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def load_scores(method, rec):
    p = WORK / "scan" / f"{rec}.npz" if method == "vjepa" else ROOT / "data" / "anomaly" / method / f"{rec}.npz"
    if not p.exists():
        return None
    d = np.load(p)
    return d["t"].astype(np.float64), d["dist"].astype(np.float32), float(d["ms_per_frame"]) if "ms_per_frame" in d else None


def persistence(dist, grid, persist=3):
    dz = dist[:, grid]
    run = np.stack([dz[i:i + persist].min(axis=0) for i in range(len(dz) - persist + 1)])
    return run.max(axis=1)


def segments(recs):
    out = []
    for s in csv.DictReader(open(DS / "annotations" / "segments.csv")):
        if s["recording"] not in recs:
            continue
        sub = s["sublabel"]
        cls = "on" if sub in ON else "close" if sub in CLOSE else "safe" if sub in SAFE else None
        out.append({"recording": s["recording"], "site": s["site"], "lighting": s["lighting"], "tags": s["tags"],
                    "start": float(s["event_start_s"]), "end": float(s["event_end_s"]), "cls": cls})
    return out


def yolo_alarms(recs):
    sys.argv = [sys.argv[0]]
    sys.path.insert(0, str(ROOT / "experiments" / "railwayvids" / "geometry"))
    from yolo_only_eval import events_for
    return {r: merge([(e["alarm_at"], e["end"]) for e in events_for(r) if e["kind"] in ("on", "close")]) for r in recs}


def gate_score(alarms, cands, segs, recs, hours):
    """E8 scoring of YOLO alarms that overlap a candidate (cands None = no gate)."""
    kept = {r: [a for a in alarms[r] if cands is None or any(overlaps(a[0], a[1], c0, c1, 0) for c0, c1 in cands[r])] for r in recs}
    real = false = 0
    for r in recs:
        for a, b in kept[r]:
            cl = {s["cls"] for s in segs if s["recording"] == r and overlaps(a, b, s["start"], s["end"])} - {None}
            real += bool(cl & {"on", "close"}); false += bool(cl) and not (cl & {"on", "close"})
    pos = [s for s in segs if s["cls"] in ("on", "close")]
    caught = sum(any(overlaps(a, b, s["start"], s["end"]) for a, b in kept[s["recording"]]) for s in pos)
    return {"recall": caught / max(1, len(pos)), "false_h": false / hours, "alarms_h": sum(map(len, kept.values())) / hours,
            "precision": real / max(1, real + false)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--recordings", nargs="*")
    ap.add_argument("--tag")
    args = ap.parse_args()
    all_recs = [r.strip() for r in open(ROOT / "data" / "gael_eval" / "recordings.txt") if r.strip()]
    recs = args.recordings or all_recs
    recs = [r for r in recs if all(load_scores(m, r) is not None for m in args.methods)]
    hours = sum(float(x["duration_s"]) for x in csv.DictReader(open(DS / "annotations" / "recordings.csv"))
                if x["recording"] in recs) / 3600
    segs = segments(set(recs))
    zones = {r: zone_grid(Zone.load(WORK / "zones" / f"{r}.json", (1280, 720)).mask) for r in recs}
    yolo = yolo_alarms(recs)
    base = gate_score(yolo, None, segs, recs, hours)
    pos_all = [s for s in segs if s["cls"] in ("on", "close")]
    L = [f"Recordings: {len(recs)} ({hours:.2f} h); scored clips {sum(s['cls'] is not None for s in segs)} "
         f"(on track {sum(s['cls'] == 'on' for s in segs)}, too close {sum(s['cls'] == 'close' for s in segs)}, "
         f"safe {sum(s['cls'] == 'safe' for s in segs)}).", ""]
    summary, curves = [], {}
    for m in args.methods:
        sc = {r: load_scores(m, r) for r in recs}
        per = {r: (sc[r][0][:len(persistence(sc[r][1], zones[r]))], persistence(sc[r][1], zones[r])) for r in recs}
        ms = [v[2] for v in sc.values() if v[2] is not None]
        # A: clip scores
        clip = []
        for s in segs:
            if s["cls"] is None:
                continue
            t, p = per[s["recording"]]
            sel = (t >= s["start"] - 1) & (t <= s["end"] + 1)
            clip.append((s["cls"], float(p[sel].max()) if sel.any() else 0.0))
        def auc(pos, neg):
            y = [1] * sum(c in pos for c, _ in clip) + [0] * sum(c in neg for c, _ in clip)
            x = [v for c, v in clip if c in pos] + [v for c, v in clip if c in neg]
            return roc_auc_score(y, x)
        a1, a2, a3 = auc({"on", "close"}, {"safe"}), auc({"on"}, {"safe"}), auc({"on"}, {"close"})
        # thresholds: quantiles of this method's own persistence scores
        allp = np.concatenate([per[r][1] for r in recs])
        thr = np.unique(np.quantile(allp, np.linspace(0.05, 0.999, 90)))
        if m == "vjepa":
            thr = np.unique(np.append(thr, VJEPA_THR))
        rows = []
        for th in thr:
            cands = {r: [(c["start"], c["end"]) for c in persistence_candidates(sc[r][0], sc[r][1], zones[r], threshold=float(th))]
                     for r in recs}
            n = sum(map(len, cands.values()))
            flagged = sum(b - a for r in recs for a, b in merge(cands[r])) / (hours * 3600)
            rec_c = sum(any(overlaps(a, b, s["start"], s["end"]) for a, b in cands[s["recording"]]) for s in pos_all) / len(pos_all)
            g = gate_score(yolo, cands, segs, recs, hours)
            rows.append({"thr": float(th), "cand_h": n / hours, "flag": flagged, "cand_recall": rec_c, **{f"g_{k}": v for k, v in g.items()},
                         "cands": cands})
        curves[m] = rows

        def at_recall(target):
            ok = [r for r in rows if r["g_recall"] >= target - 1e-9]
            return min(ok, key=lambda r: r["g_false_h"]) if ok else None
        # cross-site: threshold reaching gate recall >= 0.90 on site A, applied to site B
        xs = []
        for train, test in (("10th", "bicentennial"), ("bicentennial", "10th")):
            tr = [r for r in recs if r.startswith(train)]; te = [r for r in recs if r.startswith(test)]
            if not tr or not te:
                continue
            htr = hours * len(tr) / len(recs); hte = hours * len(te) / len(recs)
            best = None
            for row in rows:
                g = gate_score({r: yolo[r] for r in tr}, row["cands"], [s for s in segs if s["recording"] in tr], tr, htr)
                if g["recall"] >= 0.90 and (best is None or row["thr"] > best["thr"]):
                    best = row
            if best:
                g = gate_score({r: yolo[r] for r in te}, best["cands"], [s for s in segs if s["recording"] in te], te, hte)
                xs.append(f"set on {train}, tested on {test}: recall {g['recall']:.2f}, false {g['false_h']:.1f}/h")
        r84, r90 = at_recall(0.84), at_recall(0.90)
        vref = next((r for r in rows if abs(r["thr"] - VJEPA_THR) < 1e-9), None) if m == "vjepa" else None
        cand_at = lambda share: max((r for r in rows if r["flag"] <= share), key=lambda r: r["cand_recall"], default=None)
        summary.append({"m": m, "a1": a1, "a2": a2, "a3": a3, "r84": r84, "r90": r90, "xs": xs, "ms": np.mean(ms) if ms else None,
                        "c40": cand_at(0.10), "c80": cand_at(0.20), "vref": vref})
    # report
    L += ["### A. Does the score separate the labelled clips? (AUC; 0.5 = chance, 1 = perfect)", "",
          "| Method | alarm-worthy vs safe | on-track vs safe | on-track vs too-close | ms per processed frame |", "|---|---|---|---|---|"]
    for s in summary:
        L.append(f"| {NAMES[s['m']]} | {s['a1']:.2f} | {s['a2']:.2f} | {s['a3']:.2f} | {'' if s['ms'] is None else f'{s[chr(109) + chr(115)]:.1f}'} |")
    L += ["", "### A2. As a candidate finder on the continuous video (share of the labelled alarm-worthy events covered)", "",
          "| Method | recall when <= 10% of the video is flagged | recall when <= 20% is flagged |", "|---|---|---|"]
    for s in summary:
        f = lambda r: "—" if r is None else f"{r['cand_recall']:.2f} (thr {r['thr']:.3g}, {r['cand_h']:.0f} candidates/h, {r['flag']:.0%} flagged)"
        L.append(f"| {NAMES[s['m']]} | {f(s['c40'])} | {f(s['c80'])} |")
    L += ["", f"### B. As the gate in front of YOLO geometry (merged policy). YOLO alone: recall {base['recall']:.2f}, "
          f"false {base['false_h']:.1f}/h, precision {base['precision']:.2f}", "",
          "| Method | best false/h keeping recall >= 0.84 | best false/h keeping recall >= 0.90 | threshold set on one site, tested on the other (target recall 0.90) |",
          "|---|---|---|---|"]
    for s in summary:
        f = lambda r: "not reachable" if r is None else f"{r['g_false_h']:.1f}/h (recall {r['g_recall']:.2f}, precision {r['g_precision']:.2f})"
        L.append(f"| {NAMES[s['m']]} | {f(s['r84'])} | {f(s['r90'])} | {'; '.join(s['xs']) or '—'} |")
    v = next((s["vref"] for s in summary if s["vref"]), None)
    if v:
        L += ["", f"Reference: V-JEPA at its E8 threshold (0.25): {v['cand_h']:.0f} candidates/h, {v['flag']:.0%} of the video flagged, "
              f"recall of events {v['cand_recall']:.2f}; as gate recall "
              f"{v['g_recall']:.2f}, false {v['g_false_h']:.1f}/h."]
    text = "\n".join(L)
    print(text)
    tag = args.tag or "_".join(args.methods)
    (HERE / tagged(f"results_{tag}.md")).write_text(text + "\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for m, rows in curves.items():
            ax[0].plot([100 * r["flag"] for r in rows], [r["cand_recall"] for r in rows], ".-", label=NAMES[m])
            ax[1].plot([r["g_false_h"] for r in rows], [r["g_recall"] for r in rows], ".-", label=NAMES[m])
        ax[1].plot([base["false_h"]], [base["recall"]], "k*", ms=12, label="YOLO alone")
        ax[0].set(xlabel="% of video time flagged", ylabel="recall of alarm-worthy events", xlim=(0, 40), title="A2: candidate finder")
        ax[1].set(xlabel="false alarms per hour", ylabel="recall", title="B: gate in front of YOLO geometry")
        ax[0].legend(fontsize=8); ax[1].legend(fontsize=8)
        fig.tight_layout(); fig.savefig(HERE / tagged(f"curves_{tag}.png"), dpi=130)
    except Exception as e:  # noqa: BLE001
        print("plot failed:", e)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
