"""Build railway_crossing_stops_v5 next to v4 (v4 is not touched): v4 + the answers of the E42 review page
(experiments/best_pipeline/label_page.py -> v5_review_labels.json).

What each answer does:
  UN, FA  (a pipeline alarm)   a new segment for the vehicle in the alarm's box, ids k###_<recording>,
                               source = e42_alarm_review, found_by = 'best pipeline (E41): unlabelled alarm | false alarm'.
                               'no vehicle / box wrong' and 'unsure' add nothing (listed in v5_changes.csv).
          FA 'this label'      a corrected label for the v4 segment(s) at that moment
  MI, AR  (a v4 segment)       a corrected label and/or new start / end (e.g. the stop goes on after the old snippet);
                               'unsure' keeps the v4 label
  tags                         added to `tags` (on_stop_line, several_vehicles, different_vehicles, cut_off, queue, far_side)
Changed rows keep their v4 label in `label_v4` / `sublabel_v4`; `sublabel_source = v5_review`; the reviewer's note is
in `v5_note`; `reviewer` = the name given on the page. Clips are re-cut when the times change.

    .venv/bin/python experiments/railwayvids/dataset/build_v5.py [--labels data/v5_review_labels.json] [--no-zip] [--out DIR]
Writes data/railway_crossing_stops_v5/ (+ annotations/v5_changes.csv) and optionally the .zip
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

ROOT = B.ROOT
V4 = ROOT / "data" / "railway_crossing_stops_v4"
NAME = "railway_crossing_stops_v5"
LABELS = ROOT / "data" / "v5_review_labels.json"
ADD = {"UN": "unlabelled alarm", "FA": "false alarm"}
SKIP = {"no_vehicle", "unsure", None}


def label_of(sub: str) -> str:
    return "stop" if sub.startswith("on_track") else "near" if sub.startswith("near") else "debris" if sub.startswith("debris") else "moving"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, default=LABELS)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / NAME)
    ap.add_argument("--no-zip", action="store_true")
    args = ap.parse_args()
    OUT = args.out
    if (OUT / "annotations").exists():
        sys.exit(f"{OUT} exists: remove it first (clips are only cut when missing)")
    d = json.loads(args.labels.read_text()); reviewer = d.get("reviewer") or "unknown"
    v4 = list(csv.DictReader(open(V4 / "annotations" / "segments.csv")))
    fields = list(v4[0]) + [f for f in ("label_v4", "sublabel_v4", "v5_note") if f not in v4[0]]
    rec_info = {r["recording"]: r for r in csv.DictReader(open(V4 / "annotations" / "recordings.csv"))}
    zones = {p.stem: json.loads(p.read_text()) for p in (B.WORK / "zones").glob("*.json")}
    rows = {r["segment_id"]: {**{k: "" for k in fields}, **r} for r in v4}
    changes, changed, new = [], set(), []

    def cut_clip(r, rec):                                 # clip + thumbnail of a new or re-timed row
        dur = float(rec_info[rec]["duration_s"]); a, b = float(r["event_start_s"]), float(r["event_end_s"])
        ca, cb = max(0.0, a - B.PAD), min(dur, b + B.PAD)
        r["clip_start_s"], r["clip_end_s"] = round(ca, 1), round(cb, 1)
        r["clip_file"] = f"clips/{V3B.LABEL_DIR[r['label']]}/{r['segment_id']}.mp4"
        r["thumbnail"] = f"thumbnails/{r['segment_id']}.jpg"
        B.cut(B.rec_file(rec), ca, cb, OUT / r["clip_file"]); (OUT / "thumbnails").mkdir(parents=True, exist_ok=True)
        B.strip(B.rec_file(rec), a, min(dur, b), np.asarray(zones[rec]["vertices"], np.float32), OUT / r["thumbnail"])

    def relabel(r, sub, x, why):
        old = (r["label"], r["sublabel"])
        if not r["sublabel_v4"]:
            r["label_v4"], r["sublabel_v4"] = old
        if sub not in SKIP and sub != r["sublabel"]:
            r["label"], r["sublabel"] = label_of(sub), sub
            r["flag_recommended"] = str(sub in V3B.FLAG_SUBLABELS)
        r["sublabel_source"] = "v5_review"; r["reviewer"] = reviewer
        changes.append([r["segment_id"], why, f"{old[1]} -> {r['sublabel']}", r["event_start_s"], r["event_end_s"], x.get("note", "")])
        changed.add(r["segment_id"])

    n = 0
    for x in sorted(d["labels"], key=lambda x: x["id"]):
        sub, rec = x.get("sublabel"), x["recording"]
        if x["section"] in ADD:
            for sid, s2 in (x.get("existing") or {}).items():
                relabel(rows[sid], s2, {"note": f"at a {ADD[x['section']]} ({x['id']})"}, "label corrected (FA review)")
            if sub in SKIP:
                changes.append([x["id"], f"{ADD[x['section']]}: not added ({sub or 'no answer'})", "", x["start"], x["end"], x.get("note", "")])
                continue
            n += 1; sid = f"k{n:03d}_{rec}"; tags = {rec_info[rec]["lighting"]} | set(x.get("tags", []))
            r = {k: "" for k in fields}
            r.update({"segment_id": sid, "source": "e42_alarm_review", "site": rec.split("_")[0], "recording": rec,
                      "recording_file": rec_info[rec]["file"], "lighting": rec_info[rec]["lighting"],
                      "event_start_s": round(float(x["start"]), 1), "event_end_s": round(float(x["end"]), 1),
                      "label": label_of(sub), "sublabel": sub, "sublabel_source": "v5_review",
                      "found_by": f"best pipeline (E41): {ADD[x['section']]}", "flag_recommended": str(sub in V3B.FLAG_SUBLABELS),
                      "tags": ";".join(sorted(t for t in tags if t)), "reviewer_note": x.get("note", ""), "reviewer": reviewer,
                      "v5_note": f"review case {x['id']}"})
            cut_clip(r, rec); rows[sid] = r; new.append(r)
            changes.append([sid, f"new ({ADD[x['section']]})", sub, r["event_start_s"], r["event_end_s"], x.get("note", "")])
        else:
            sid = x["old"][0]; r = rows[sid]
            retime = abs(float(x["start"]) - float(r["event_start_s"])) > 0.05 or abs(float(x["end"]) - float(r["event_end_s"])) > 0.05
            if sub in SKIP and not retime and not x.get("tags") and not x.get("note"):
                continue
            old_t = (r["event_start_s"], r["event_end_s"])
            relabel(r, sub, x, {"MI": "missed clip reviewed", "AR": "'On another road' clip reviewed"}[x["section"]])
            if retime:
                r["event_start_s"], r["event_end_s"] = round(float(x["start"]), 1), round(float(x["end"]), 1)
                changes[-1][1] += f"; times {old_t[0]}-{old_t[1]} -> {r['event_start_s']}-{r['event_end_s']}"
                changes[-1][3:5] = [r["event_start_s"], r["event_end_s"]]
            r["tags"] = ";".join(sorted(set(filter(None, r["tags"].split(";"))) | set(x.get("tags", []))))
            if x.get("note"):
                r["v5_note"] = x["note"]
            if retime:
                r["segment_id_v4_clip"] = r["clip_file"]; cut_clip(r, rec)
    # files: link everything of v4 except the clips / thumbnails of re-timed or re-folded rows (new ones are cut above)
    own = {r["clip_file"] for r in rows.values() if r["segment_id"] in changed or r in new} | \
          {r["thumbnail"] for r in rows.values() if r["segment_id"] in changed or r in new}
    for p in V4.rglob("*"):
        rel = str(p.relative_to(V4))
        if p.is_file() and p.name != ".DS_Store" and p.parent.name != "annotations" and p.name != "README.md" and rel not in own:
            V3B.link(p, OUT / rel)
    for r in rows.values():                               # relabelled but not re-timed: the v4 clip into its new folder
        if r["segment_id"] in changed and not (OUT / r["clip_file"]).exists():
            v4clip = next((V4 / "clips").glob(f"*/{r['segment_id']}.mp4"))
            r["clip_file"] = f"clips/{V3B.LABEL_DIR[r['label']]}/{r['segment_id']}.mp4"
            V3B.link(v4clip, OUT / r["clip_file"])
            if not (OUT / r["thumbnail"]).exists():
                V3B.link(V4 / r["thumbnail"], OUT / r["thumbnail"])
    for r in rows.values():
        r.pop("segment_id_v4_clip", None)
    out_rows = sorted(rows.values(), key=lambda r: (r["recording"], float(r["event_start_s"])))
    (OUT / "annotations").mkdir(parents=True, exist_ok=True)
    V3B.link(V4 / "annotations" / "recordings.csv", OUT / "annotations" / "recordings.csv")
    (OUT / "annotations" / "segments.json").write_text(json.dumps(out_rows, indent=1))
    with open(OUT / "annotations" / "segments.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(out_rows)
    with open(OUT / "annotations" / "v5_changes.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["segment_id", "change", "label", "event_start_s", "event_end_s", "reviewer_note"]); w.writerows(changes)
    # README: v4's, with counts updated and a "new in v5" section
    t = (V4 / "README.md").read_text().replace("# Railway crossing stops — v4", "# Railway crossing stops — v5")
    lab = Counter(r["label"] for r in new); kinds = Counter(c[1].split(";")[0] for c in changes)
    sec = (f"## What's new in v5\n\nv4 plus the review of the moments where the best pipeline (E41) and the v4 labels disagree "
           f"(experiment E42), by {reviewer}; v4 is unchanged and still available.\n\n"
           f"- **{len(new)} new segments** (`source = e42_alarm_review`, ids `k###_<recording>`): the vehicle of a pipeline alarm "
           f"at an unlabelled moment or on a moment labelled safe. Labels: {lab['stop']} on the tracks, {lab['near']} too close, "
           f"{lab['moving']} moving, {lab['debris']} debris.\n"
           f"- **{len(changed)} v4 segments changed** (label and/or times; `label_v4` / `sublabel_v4` keep the v4 label, "
           "`sublabel_source = v5_review`, the reviewer's note is in `v5_note`): missed clips whose stop goes on after the old "
           "snippet now end when the vehicle leaves; clips noted 'On another road' are settled.\n"
           "- **New tags:** `several_vehicles` (the alarm's box covers 2+ vehicles), `different_vehicles` (different vehicles "
           "passing, no single stop), `cut_off` (vehicle cut off by the picture edge), `queue`, `far_side`.\n"
           "- Every change is listed in `annotations/v5_changes.csv` (" + ", ".join(f"{k}: {v}" for k, v in kinds.most_common()) + ").\n\n")
    t = t.replace("## What's new in v4", sec + "## What's new in v4", 1)
    t = re.sub(r"\| Segments \| \*\*\d+\*\*: ", f"| Segments | **{len(out_rows)}**: ", t)
    sub = Counter(r["sublabel"] for r in out_rows); tag = Counter(x for r in out_rows for x in r["tags"].split(";") if x)
    t = re.sub(r"\*\*Sub-labels\*\* \(`sublabel`\): .*\n",
               "**Sub-labels** (`sublabel`): " + ", ".join(f"`{k}` {v}" for k, v in sub.most_common()) + ".\n", t)
    t = re.sub(r"\*\*Tags\*\* \(`tags`, `;`-separated\): .*\n",
               "**Tags** (`tags`, `;`-separated): " + ", ".join(f"`{k}` {v}" for k, v in tag.most_common()) + ".\n", t)
    t = t.replace("annotations/v4_changes.csv         the 38 rows added in v4\n",
                  "annotations/v4_changes.csv         the 38 rows added in v4\n"
                  "annotations/v5_changes.csv         every row added or changed in v5\n")
    (OUT / "README.md").write_text(t)
    print(f"dataset: {OUT} ({len(out_rows)} segments; +{len(new)} new, {len(changed)} changed) | "
          f"new {dict(Counter(r['sublabel'] for r in new))}")
    if not args.no_zip:
        zpath = OUT.parent / f"{NAME}.zip"
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:
            for p in sorted(OUT.rglob("*")):
                if p.is_file() and p.name != ".DS_Store":
                    z.write(p, Path(NAME) / p.relative_to(OUT))
        print(f"zip: {zpath} ({zpath.stat().st_size / 1e9:.2f} GB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
