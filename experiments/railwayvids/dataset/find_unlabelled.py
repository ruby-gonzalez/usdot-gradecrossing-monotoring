"""Flagged but unlabelled moments: everything any of our detectors raised that overlaps none of the
355 labelled segments of railway_crossing_stops_v2 (event times +- 1 s).

Sources (all over the 23 recordings unless noted):
  yolo_e8        YOLO geometry, merged policy (E8: box footprint, old zones)
  yolo_fix12     YOLO geometry with fixes 1+2 (E19): cut-off-box footprint + new rail zone, and
                 mask footprint + new rail zone + too-close areas (union of the two)
  gael_3s        Gael's pipeline tracks, footprint on / within 0.75 box-heights for >= 3 s (13 recordings)
  vjepa_020      V-JEPA persistence candidates at threshold 0.20 (the reviewed scan used 0.25)
  resnet         ResNet-18 persistence candidates (E14) at threshold 0.232 (~20 % of the video flagged)
Overlapping flags from different sources are merged into one item; items are ranked by how many
sources agree.

    .venv-vjepa/bin/python experiments/railwayvids/dataset/find_unlabelled.py
Writes data/railwayvids_work/unlabelled/candidates.json and prints a summary.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.argv = [sys.argv[0]]
for p in (ROOT, ROOT / "experiments" / "railwayvids" / "geometry", ROOT / "experiments" / "gael_eval"):
    sys.path.insert(0, str(p))
import error_audit as A  # noqa: E402
import fix12_combo as C  # noqa: E402
import fix2_zones as Z  # noqa: E402
from pipelines.common.geometry import Zone  # noqa: E402
from pipelines.common.vjepa import persistence_candidates, zone_grid  # noqa: E402

OUT = A.WORK / "unlabelled"
TOL = 1.0


def merge_tagged(items):
    """[(a, b, source)] -> [(a, b, {sources})], merging overlaps (gap <= 1 s)."""
    out = []
    for a, b, s in sorted(items):
        if out and a <= out[-1][1] + TOL:
            out[-1] = (out[-1][0], max(out[-1][1], b), out[-1][2] | {s})
        else:
            out.append((a, b, {s}))
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    recs = sorted(p.stem for p in (A.WORK / "yolo_full").glob("*.json"))
    labelled = {}
    for s in csv.DictReader(open(A.DS / "annotations" / "segments.csv")):
        labelled.setdefault(s["recording"], []).append((float(s["event_start_s"]), float(s["event_end_s"])))
    cl = {r: A.clusters(r, json.loads((A.WORK / "yolo_full" / f"{r}.json").read_text())["frames"]) for r in recs}
    zm = {r: Z.masks(json.loads((Z.Z2 / f"{r}.json").read_text())) for r in recs}
    store = C.load_store()
    flags = {r: [] for r in recs}
    for r in recs:
        old_m, old_dt = A.zone(r)[:2]; nm, ndt, appr = zm[r]
        for c in cl[r]:
            if c["dur"] < A.STAT:
                continue
            a, b = c["start"] + A.STAT, c["last"]
            if c["kind"]:
                flags[r].append((a, b, "yolo_e8"))
            if C.decide(C.footprint_pixels(c, store, r, "trunc", None), nm, ndt, appr, "dist") or \
               C.decide(C.footprint_pixels(c, store, r, "mask", 0.25), nm, ndt, appr, "areas"):
                flags[r].append((a, b, "yolo_fix12"))
    # Gael's pipeline (finished recordings only)
    import analyze_gael as G
    for r in recs:
        if not (G.LOGS / "default" / f"{r}.done").exists():
            continue
        head, fr = G.load("default", r)
        z = Zone.load(A.WORK / "zones" / f"{r}.json", (1280, 720))
        al = G.runs([f["t"] for f in fr], G.recompute(fr, z, "near", int(round(3 * head["fps"]))))
        flags[r] += [(a, b, "gael_3s") for a, b in al]
    # V-JEPA (lower threshold) and ResNet-18 persistence candidates
    for r in recs:
        grid = zone_grid(Zone.load(A.WORK / "zones" / f"{r}.json", (1280, 720)).mask)
        for src, path, thr in (("vjepa_020", A.WORK / "scan" / f"{r}.npz", 0.20),
                               ("resnet", ROOT / "data" / "anomaly" / "resnet_cos" / f"{r}.npz", 0.232)):
            d = np.load(path)
            for cnd in persistence_candidates(d["t"].astype(np.float64), d["dist"].astype(np.float32), grid, threshold=thr):
                flags[r].append((cnd["alarm_at"], cnd["end"], src))
    items, per_source = [], Counter()
    for r in recs:
        for a, b, srcs in merge_tagged(flags[r]):
            if any(A.overlaps(a, b, s0, s1, TOL) for s0, s1 in labelled.get(r, [])):
                continue
            items.append({"recording": r, "start": round(max(0.0, a - 3.0), 1), "end": round(b + 1.0, 1),
                          "sources": sorted(srcs), "n_sources": len(srcs)})
            for s in srcs:
                per_source[s] += 1
    items.sort(key=lambda x: (-x["n_sources"], x["recording"], x["start"]))
    (OUT / "candidates.json").write_text(json.dumps(items, indent=1))
    dur = np.array([x["end"] - x["start"] for x in items])
    print(f"unlabelled flagged items: {len(items)}  (median length {np.median(dur):.0f} s, total {dur.sum() / 60:.0f} min)")
    print("items flagged by each source:", dict(per_source))
    print("by number of agreeing sources:", dict(sorted(Counter(x["n_sources"] for x in items).items(), reverse=True)))
    print("by site:", dict(Counter(x["recording"].split("_")[0] for x in items)))
    combos = Counter(tuple(x["sources"]) for x in items)
    print("most common source combinations:")
    for k, v in combos.most_common(12):
        print(f"  {v:4d}  {' + '.join(k)}")
    long_ = [x for x in items if x["end"] - x["start"] > 120]
    print(f"items longer than 2 min: {len(long_)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
