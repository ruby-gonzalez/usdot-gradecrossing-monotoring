"""Build railway_crossing_stops_v4 next to v3 (v3 is not touched): v3 + the 38 V-JEPA candidates of E30, labelled by
R. Gonzalez (data/vjepa_e30_review_labels.json).

Label mapping (agreed with S. Chuprov, 2026-10-15):
  stop                                   -> on_track_partial ("front of the vehicle ... on the tracks", "slightly")
  near, "past the tracks"                -> near_exit_side (stopped just after the tracks)
  near, "on the stop line" (not "past")  -> near_foul_zone, tag on_stop_line (score either way)
  near, "past the (stop) line"           -> near_foul_zone
  moving                                 -> moving_normal
New segments: v_###_<recording> ids are j###_<recording>, source = vjepa_e30_review, found_by = E30 flag.

    .venv/bin/python experiments/railwayvids/dataset/build_v4.py [--no-zip]
Writes data/railway_crossing_stops_v4/ (+ annotations/v4_changes.csv) and optionally the .zip
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_dataset as B  # noqa: E402
import build_v3 as V3B  # noqa: E402
from derive_labels import has  # noqa: E402

ROOT = B.ROOT
V3 = ROOT / "data" / "railway_crossing_stops_v3"
NAME = "railway_crossing_stops_v4"
OUT = ROOT / "data" / NAME
LABELS = ROOT / "data" / "vjepa_e30_review_labels.json"
CANDS = B.WORK / "review_vjepa_e30" / "candidates.json"


def map_label(label: str, note: str) -> tuple[str, str, set[str]]:
    n = note.lower()
    if label == "stop":
        return "stop", ("on_track_partial" if has(n, r"front", r"slightly", r"\bpart\b") else "on_track_full"), set()
    if label == "near":
        if has(n, r"past the tracks", r"after the tracks"):
            return "near", "near_exit_side", set()
        if has(n, r"on the stop line") and not has(n, r"past the (stop )?line"):
            return "near", "near_foul_zone", {"on_stop_line"}
        if has(n, r"past the (stop )?line", r"beyond the stop line"):
            return "near", "near_foul_zone", set()
        if has(n, r"behind the stop line", r"not past"):
            return "near", "near_behind_stop_line", set()
        return "near", "near_unspecified", set()
    if label == "moving":
        return "moving", "moving_normal", set()
    return "unsure", "unsure", set()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-zip", action="store_true")
    args = ap.parse_args()
    v3 = list(csv.DictReader(open(V3 / "annotations" / "segments.csv")))
    fields = list(v3[0])
    for p in V3.rglob("*"):                                   # hard-link everything of v3 (no extra disk space)
        if p.is_file() and p.name != ".DS_Store" and p.parent.name != "annotations" and p.name != "README.md":
            V3B.link(p, OUT / p.relative_to(V3))
    V3B.link(V3 / "annotations" / "recordings.csv", OUT / "annotations" / "recordings.csv")
    rec_info = {r["recording"]: r for r in csv.DictReader(open(V3 / "annotations" / "recordings.csv"))}
    zones = {p.stem: json.loads(p.read_text()) for p in (B.WORK / "zones").glob("*.json")}
    cand = {c["id"]: c for c in json.loads(CANDS.read_text())}
    labels = json.loads(LABELS.read_text())["labels"]
    assert len(labels) == 38 and all(x["id"] in cand for x in labels)
    rows = [dict(r) for r in v3]
    new = []
    for x in labels:
        c = cand[x["id"]]; rec = x["recording"]
        assert c["recording"] == rec and abs(c["start"] - x["start"]) < 0.01
        lab, sub, extra = map_label(x["label"], x.get("note", ""))
        sid = f"{x['id']}_{rec}"
        dur = float(rec_info[rec]["duration_s"])
        ca, cb = max(0.0, x["start"] - B.PAD), min(dur, x["end"] + B.PAD)
        clip_rel = f"clips/{V3B.LABEL_DIR[lab]}/{sid}.mp4"
        B.cut(B.rec_file(rec), ca, cb, OUT / clip_rel)
        B.strip(B.rec_file(rec), x["start"], min(dur, x["end"]), np.asarray(zones[rec]["vertices"], np.float32),
                OUT / "thumbnails" / f"{sid}.jpg")
        tags = V3B.ruby_tags(x.get("note", ""), rec_info[rec]["lighting"]) | extra
        r = {k: "" for k in fields}
        r.update({"segment_id": sid, "clip_file": clip_rel, "thumbnail": f"thumbnails/{sid}.jpg", "source": "vjepa_e30_review",
                  "site": rec.split("_")[0], "recording": rec, "recording_file": rec_info[rec]["file"],
                  "lighting": rec_info[rec]["lighting"], "event_start_s": round(x["start"], 1), "event_end_s": round(x["end"], 1),
                  "clip_start_s": round(ca, 1), "clip_end_s": round(cb, 1), "label": lab, "sublabel": sub,
                  "sublabel_source": "relabel_page", "found_by": c["src"],
                  "flag_recommended": str(sub in V3B.FLAG_SUBLABELS), "tags": ";".join(sorted(tags)),
                  "reviewer_note": x.get("note", "").strip(), "reviewer": V3B.RUBY, "sublabel_ruby": sub})
        rows.append(r); new.append(r)
    rows.sort(key=lambda r: (r["recording"], float(r["event_start_s"])))
    (OUT / "annotations").mkdir(parents=True, exist_ok=True)
    (OUT / "annotations" / "segments.json").write_text(json.dumps(rows, indent=1))
    with open(OUT / "annotations" / "segments.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    with open(OUT / "annotations" / "v4_changes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["segment_id", "change", "label", "sublabel", "tags", "found_by", "reviewer", "reviewer_note"])
        for r in new:
            w.writerow([r["segment_id"], "new (E30 V-JEPA candidate)", r["label"], r["sublabel"], r["tags"], r["found_by"],
                        r["reviewer"], r["reviewer_note"]])
    # README: v3's, with counts updated and a "new in v4" section
    t = (V3 / "README.md").read_text().replace("# Railway crossing stops — v3", "# Railway crossing stops — v4")
    src = Counter(r["source"] for r in rows); sub = Counter(r["sublabel"] for r in rows)
    tag = Counter(x for r in rows for x in r["tags"].split(";") if x); lab = Counter(r["label"] for r in new)
    v_only = sum("V-JEPA only" in r["found_by"] for r in new)
    v_only_alarm = sum("V-JEPA only" in r["found_by"] and r["label"] in ("stop", "near") for r in new)
    sec = (f"## What's new in v4\n\nv3 plus **{len(new)} segments** found by V-JEPA with a labelled normal (experiment E30) and "
           f"labelled by {V3B.RUBY}; v3 is unchanged and still available. Labels: {lab['stop']} on the tracks, {lab['near']} too "
           f"close, {lab['moving']} moving. {v_only} were flagged by V-JEPA only (YOLO + geometry did not alarm); "
           f"{v_only_alarm} of those are alarm-worthy.\n\n"
           "- **`source = vjepa_e30_review`**, ids `j###_<recording>`; `found_by` says whether YOLO also alarmed and the danger score.\n"
           "- **New tag `on_stop_line`**: the vehicle stands *on* the stop line rather than past it. Counted as `near_foul_zone`; "
           "filter on the tag to score these either way.\n"
           "- Vehicles stopped just past the tracks are `near_exit_side`.\n"
           "- Every added row is listed in `annotations/v4_changes.csv`.\n\n")
    t = t.replace("## What's new in v3", sec + "## What's new in v3", 1)
    t = re.sub(r"\| Segments \| \*\*\d+\*\*: ", f"| Segments | **{len(rows)}**: ", t)
    t = t.replace(f"{src['multi_scan_review']} by the v3 multi-scanner review,",
                  f"{src['multi_scan_review']} by the v3 multi-scanner review, {src['vjepa_e30_review']} by the v4 V-JEPA review,")
    t = re.sub(r"\*\*Sub-labels\*\* \(`sublabel`\): .*\n",
               "**Sub-labels** (`sublabel`): " + ", ".join(f"`{k}` {v}" for k, v in sub.most_common()) + ".\n", t)
    t = re.sub(r"\*\*Tags\*\* \(`tags`, `;`-separated\): .*\n",
               "**Tags** (`tags`, `;`-separated): " + ", ".join(f"`{k}` {v}" for k, v in tag.most_common()) + ".\n", t)
    by_rev = Counter(r["reviewer"] for r in rows)
    t = re.sub(r"the `reviewer` column: .*?S\. Chuprov \d+\.", "the `reviewer` column: " + ", ".join(f"{k} {v}" for k, v in by_rev.most_common()) + ".", t)
    rv = lambda l: sum(1 for r in rows if r["label"] == l and r["source"] != "original_clip")
    for l in ("stop", "near", "moving"):
        t = re.sub(rf"(\| `{l}`:[^|]*\|[^|]*\| )\d+( \|)", rf"\g<1>{rv(l)}\g<2>", t)
    t = t.replace("(`vjepa_scan_review` | `yolo_scan_review` | `multi_scan_review` | `original_clip`)",
                  "(`vjepa_scan_review` | `yolo_scan_review` | `multi_scan_review` | `vjepa_e30_review` | `original_clip`)")
    t = t.replace("annotations/v3_changes.csv         every row changed or added in v3, with the v2 label\n",
                  "annotations/v3_changes.csv         every row changed or added in v3, with the v2 label\n"
                  "annotations/v4_changes.csv         the 38 rows added in v4\n")
    (OUT / "README.md").write_text(t)
    print(f"dataset: {OUT} ({len(rows)} segments; +{len(new)}) | new labels {dict(Counter((r['label'], r['sublabel']) for r in new))}")
    if not args.no_zip:
        zpath = ROOT / "data" / f"{NAME}.zip"
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:
            for p in sorted(OUT.rglob("*")):
                if p.is_file() and p.name != ".DS_Store":
                    z.write(p, Path(NAME) / p.relative_to(OUT))
        print(f"zip: {zpath} ({zpath.stat().st_size / 1e9:.2f} GB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
