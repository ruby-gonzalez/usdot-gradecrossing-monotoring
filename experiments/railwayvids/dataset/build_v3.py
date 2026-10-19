"""Build railway_crossing_stops_v3 next to v2 (v2 is not touched): v2 + the labels of a second reviewer (R. Gonzalez).

Changes from v2:
  unsure      Ruby's decisions on the 6 unsure clips (her annotations2/ of the v2 folder): 5 -> moving, c076 -> debris
  near        Ruby's relabel of the 59 "near, no note" segments (near_relabel page: on the tracks / too close / safe)
  new         Ruby's labels of the 164 flagged-but-unlabelled moments (unlabelled review page), cut as new clips u###_<rec>
New label `debris` (folder clips/debris/): the main event is an object that is not a vehicle or person on / at the tracks.
The `debris` tag stays on every clip where debris is visible, whatever its label.

Unchanged files are hard-linked from v2 (no extra disk space); new clips are cut from the raw recordings.

    .venv/bin/python experiments/railwayvids/dataset/build_v3.py [--no-zip]
Writes data/railway_crossing_stops_v3/ (and data/railway_crossing_stops_v3.zip)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_dataset as B  # noqa: E402
from derive_labels import has, tags as note_tags  # noqa: E402

ROOT = B.ROOT
V2 = ROOT / "data" / "railway_crossing_stops_v2"
NAME = "railway_crossing_stops_v3"
OUT = ROOT / "data" / NAME
RUBY_NEAR = ROOT / "data" / "near_relabel_labels(1)_labeled by Ruby.json"
RUBY_NEW = ROOT / "data" / "unlabelled_review_labels_labeled by ruby.json"
RUBY = "R. Gonzalez"
ADJ = "S. Chuprov"
DECISIONS = ROOT / "data" / "relabel_v3_decisions.json"   # adjudication page (make_relabel_page.py), applied last
SAFE = {"near_behind_stop_line", "moving_normal", "moving_slow_or_brief_stop", "moving_cross_road"}
LABEL_DIR = {**B.LABEL_DIR, "debris": "debris"}
FLAG_SUBLABELS = B.FLAG_SUBLABELS | {"debris_on_track"}

# Ruby's annotations2/segments.json (6 rows changed; taken over by hand, her file was re-saved by Excel)
UNSURE = {
    "c008_10th_DSCF0270": ("moving", "moving_slow_or_brief_stop", None),
    "c022_10th_DSCF0302": ("moving", "moving_normal", None),
    "c058_10th_DSCF0320": ("moving", "moving_slow_or_brief_stop", None),
    "c072_10th_DSCF0344": ("moving", "moving_slow_or_brief_stop",
                           "white truck stops and spends around 3 seconds on the track, but moving slowly, so more like a "
                           "normal traffic, is not stopped on tracks for enough time to be alert"),
    "c076_10th_DSCF0348": ("debris", "debris_on_track", None),
    "c077_10th_DSCF0348": ("moving", "moving_normal",
                           "severe weather, rain, wind, shaking camera, palm leaves being blown by the wind through the tracks, "
                           "single car passes by, can be normal traffic"),
}


def ruby_tags(note: str, lighting: str) -> set[str]:
    n = note.lower()
    t = set(note_tags(n, lighting))
    if has(n, r"camera movement", r"movement in camera", r"camera shaking"):
        t.add("camera_shake")
    return t


def near_relabel(label: str, note: str) -> tuple[str, str]:
    """near_relabel page: stop = on the tracks, near = too close (past the stop line), moving = safe."""
    n = note.lower()
    if label == "stop":
        return "stop", "on_track_partial" if has(n, r"slightly", r"\bpart\b", r"a bit of") else "on_track_full"
    if label == "near":
        return "near", "near_foul_zone"
    if label == "moving":
        if has(n, r"another road"):
            return "moving", "moving_cross_road"     # stopped on the parallel road, as v2's moving_cross_road
        return "near", "near_behind_stop_line"       # safe, waiting behind the stop line
    return "unsure", "unsure"


def new_moment(label: str, note: str) -> tuple[str, str]:
    """unlabelled review page: stop / near (with note) / moving / unsure, as the v1-v2 reviewer page."""
    n = note.lower()
    if label == "stop":
        return "stop", "on_track_partial" if has(n, r"slightly", r"\bpart\b") else "on_track_full"
    if label == "near":
        if has(n, r"not past", r"behind the stop line", r"before the stop line"):
            return "near", "near_behind_stop_line"
        if has(n, r"past the (stop )?line", r"beyond the stop line"):
            return "near", "near_foul_zone"
        return "near", "near_unspecified"           # e.g. "on another road": not reliable as a sub-label
    if label == "moving":
        return "moving", "moving_normal"            # "on another road" is used as a default note, so no cross-road sub-label
    return "unsure", "unsure"


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        os.link(src, dst)


def readme(rows: list[dict], changes: Counter) -> str:
    t = (V2 / "README.md").read_text()
    src = Counter(r["source"] for r in rows)
    lab = Counter(r["label"] for r in rows)
    sub = Counter(r["sublabel"] for r in rows)
    tag = Counter(x for r in rows for x in r["tags"].split(";") if x)
    by_rev = Counter(r["reviewer"] for r in rows)
    new = (f"## What's new in v3\n\n"
           f"v2 plus the labels of a second reviewer ({RUBY}), with disagreements settled by {ADJ}; v2 is unchanged "
           f"and still available.\n\n"
           f"| Change | Segments |\n|---|---|\n"
           f"| The 6 `unsure` clips decided: 5 → `moving`, 1 → new label `debris` | {changes['unsure']} |\n"
           f"| `near_unspecified` (\"near\", no note) relabelled as on the tracks / too close / safe | {changes['near']} |\n"
           f"| New segments: moments flagged by the scanners (YOLO geometry with the redrawn zones, Gael's pipeline, "
           f"class-agnostic change detectors) that no one had labelled | {changes['new']} |\n"
           f"| Adjudication: every Ruby relabel of a v2 segment, plus every segment labelled safe where the detector alarms "
           f"and a vehicle in the same place is labelled on the tracks / too close elsewhere; final label by {ADJ} "
           f"({changes['adjudication_changed']} of {changes['adjudicated']} changed) | {changes['adjudicated']} |\n\n"
           f"- **\"Too close\" rule (from the adjudication):** a vehicle that stands **past the stop line, next to the rails, "
           f"on either side of the tracks** is `near_foul_zone` (or `near_exit_side` just after the tracks), even when it is "
           f"waiting for the cross-road light, e.g. the far corner at 10th or the foreground lane at bicentennial. "
           f"Safe means waiting **behind** the stop line, or driving / stopped on the cross road away from the rails. "
           f"Labels are about the vehicle that is close to the rails, not about other traffic in the clip.\n"
           f"- **Adjudication columns:** `sublabel_ruby` (Ruby's label, when she labelled the row) and `adjudication_note`. "
           f"Rows decided on the adjudication page have `reviewer = {ADJ}`; `sublabel_source = adjudication` where that "
           f"changed the label.\n"
           f"- **Reviewer:** the `reviewer` column: {', '.join(f'{k} {v}' for k, v in by_rev.most_common())}. "
           f"`label_v2` / `sublabel_v2` keep the v2 label of every changed row.\n"
           f"- **New label `debris`** (`clips/debris/`): the main event is an object that is not a vehicle or a person "
           f"on or at the tracks (c076: a cardboard box on the rails during the storm). The `debris` *tag* stays on every "
           f"segment where debris is visible, whatever its label (e.g. c077, c078: palm leaves and debris blowing across "
           f"while traffic passes).\n"
           f"- **New segments** `u###_<recording>` (`source = multi_scan_review`): `found_by` names the scanners that flagged "
           f"them. Most are `moving` (traffic on the cross road or passing through), so they are hard negatives.\n"
           f"- **Caution on notes:** in the new segments the note \"On another road\" was used as a default for passing "
           f"traffic, so it is not used to derive `moving_cross_road` there. Two `near` segments with only that note "
           f"stay `near_unspecified`.\n"
           f"- **Overlaps:** {changes['overlap']} new segments partly overlap a v2 segment (listed in "
           f"`annotations/v3_changes.csv`).\n\n")
    t = t.replace("# Railway crossing stops — v2", "# Railway crossing stops — v3")
    t = t.replace("## Start here", new + "## Start here", 1)
    seg_line = (f"| Segments | **{len(rows)}**: {src['vjepa_scan_review']} found by the V-JEPA scan, {src['yolo_scan_review']} by "
                f"the YOLO scan, {src['multi_scan_review']} by the v3 multi-scanner review, {src['original_clip']} original "
                f"hand-picked clips (`found_by` column) |")
    t = re.sub(r"\| Segments \| \*\*.*\n", seg_line + "\n", t)
    rv = lambda l: sum(1 for r in rows if r["label"] == l and r["source"] != "original_clip")
    og = lambda l: sum(1 for r in rows if r["label"] == l and r["source"] == "original_clip")
    table = ("| Label | Folder | Reviewed scan segments | Original clips |\n|---|---|---|---|\n"
             f"| `stop`: a vehicle makes a complete stop **on the tracks** (any part of it over a rail) for > 3 s | `clips/on_track_stop/`, `clips/original_on_track_stop/` | {rv('stop')} | {og('stop')} |\n"
             f"| `near`: a vehicle stops **near but not on** the tracks | `clips/near_track_stop/` | {rv('near')} | — |\n"
             f"| `moving`: moving traffic, no stop (or a stop on the cross road) | `clips/moving_or_no_stop/`, `clips/original_normal/` | {rv('moving')} | {og('moving')} |\n"
             f"| `debris`: an object that is not a vehicle or person on / at the tracks | `clips/debris/` | {rv('debris')} | — |\n"
             f"| `unsure` | `clips/unsure/` | {rv('unsure')} | — |\n")
    t = re.sub(r"\| Label \| Folder \|.*?\n\n", table + "\n", t, count=1, flags=re.S)
    t = re.sub(r"\*\*Sub-labels\*\* \(`sublabel`\): .*\n",
               "**Sub-labels** (`sublabel`): " + ", ".join(f"`{k}` {v}" for k, v in sub.most_common()) + ".\n", t)
    t = t.replace("| `moving_normal` / `moving_slow_or_brief_stop`",
                  "| `debris_on_track` | an object (box, cone, branch…) lies on or blows across the rails |\n"
                  "| `moving_normal` / `moving_slow_or_brief_stop`")
    t = re.sub(r"\*\*Tags\*\* \(`tags`, `;`-separated\): .*\n",
               "**Tags** (`tags`, `;`-separated): " + ", ".join(f"`{k}` {v}" for k, v in tag.most_common()) + ".\n", t)
    t = t.replace("(`vjepa_scan_review` | `yolo_scan_review` | `original_clip`), `found_by`.",
                  "(`vjepa_scan_review` | `yolo_scan_review` | `multi_scan_review` | `original_clip`), `found_by`.\n"
                  "- **Review (v3):** `reviewer`, `label_v2`, `sublabel_v2` (empty when the row is unchanged from v2).")
    t = t.replace("`sublabel_source = derived_from_note`); check them",
                  "`sublabel_source = derived_from_note`; Ruby's relabels: `relabel_page`); check them")
    t = t.replace("annotations/recordings.csv         recording id",
                  "annotations/v3_changes.csv         every row changed or added in v3, with the v2 label\n"
                  "annotations/recordings.csv         recording id")
    assert lab["debris"] == 1
    return t


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-zip", action="store_true")
    args = ap.parse_args()
    v2 = list(csv.DictReader(open(V2 / "annotations" / "segments.csv")))
    for sub in ("zones", "references"):
        for p in (V2 / sub).iterdir():
            link(p, OUT / sub / p.name)
    link(V2 / "annotations" / "recordings.csv", OUT / "annotations" / "recordings.csv")
    light = {r["recording"]: r["lighting"] for r in csv.DictReader(open(V2 / "annotations" / "recordings.csv"))}
    rec_info = {r["recording"]: r for r in csv.DictReader(open(V2 / "annotations" / "recordings.csv"))}

    near = {x["id"]: x for x in json.load(open(RUBY_NEAR))["labels"]}
    dec = {d["id"]: d for d in json.load(open(DECISIONS))["decisions"]} if DECISIONS.exists() else {}

    def adjudicate(r, old_label, old_sub):
        """Apply the final decision of the adjudication page (if any) to row r."""
        r["sublabel_ruby"] = r["sublabel"] if r["reviewer"] == RUBY else ""
        r["adjudication_note"] = ""
        d = dec.get(r["segment_id"])
        if d:
            changed = d["sublabel"] != r["sublabel"]
            changes["adjudicated"] += 1
            changes["adjudication_changed"] += changed
            if changed:
                if not r["label_v2"] and old_label is not None:
                    r["label_v2"], r["sublabel_v2"] = old_label, old_sub
                r["sublabel_source"] = "adjudication"
            r.update({"label": d["label"], "sublabel": d["sublabel"], "reviewer": ADJ, "adjudication_note": d.get("note", "")})
        says = "reviewer_says_flag" in r["tags"] and r["sublabel"] not in SAFE
        r["flag_recommended"] = r["sublabel"] in FLAG_SUBLABELS or says
    changes = Counter()
    rows = []
    for s in v2:
        r = dict(s)
        r.update({"reviewer": "original", "label_v2": "", "sublabel_v2": ""})
        sid = s["segment_id"]
        new = None
        if sid in UNSURE:
            lab, sub, note = UNSURE[sid]; new = (lab, sub); changes["unsure"] += 1
            if note:
                r["reviewer_note"] = note
        elif sid in near:
            assert s["sublabel"] == "near_unspecified", sid
            x = near[sid]; new = near_relabel(x["label"], x["note"]); changes["near"] += 1
            r["reviewer_note"] = x["note"]
            r["tags"] = ";".join(sorted(set(filter(None, s["tags"].split(";"))) | ruby_tags(x["note"], s["lighting"])))
        if new:
            r.update({"label_v2": s["label"], "sublabel_v2": s["sublabel"], "label": new[0], "sublabel": new[1],
                      "reviewer": RUBY, "sublabel_source": "relabel_page"})
            if "reviewer_says_flag" in r["tags"] and not has(r["reviewer_note"].lower(), r"flag"):
                r["tags"] = ";".join(t for t in r["tags"].split(";") if t != "reviewer_says_flag")
        adjudicate(r, s["label"], s["sublabel"])
        folder = s["clip_file"].split("/")[1]
        if r["label"] != s["label"]:
            folder = LABEL_DIR[r["label"]]
        r["clip_file"] = f"clips/{folder}/{Path(s['clip_file']).name}"
        link(V2 / s["clip_file"], OUT / r["clip_file"])
        link(V2 / s["thumbnail"], OUT / r["thumbnail"])
        rows.append(r)
    assert changes["near"] == 59 and changes["unsure"] == 6, changes

    cand = {c["id"]: c for c in json.load(open(B.WORK / "review_unlabelled" / "candidates.json"))}
    zones = {p.stem: json.loads(p.read_text()) for p in (B.WORK / "zones").glob("*.json")}
    overlaps = []
    for k, x in enumerate(json.load(open(RUBY_NEW))["labels"], 1):
        c = cand[x["id"]]; rec = x["recording"]
        assert abs(c["start"] - x["start"]) < 0.01 and c["recording"] == rec
        rlab, rsub = new_moment(x["label"], x["note"])                  # Ruby's label
        sid = f"{x['id']}_{rec}"
        lab = dec[sid]["label"] if sid in dec else rlab                # final label (decides the clip folder)
        dur = float(rec_info[rec]["duration_s"])
        ca, cb = max(0.0, x["start"] - B.PAD), min(dur, x["end"] + B.PAD)
        clip_rel = f"clips/{LABEL_DIR[lab]}/{sid}.mp4"
        B.cut(B.rec_file(rec), ca, cb, OUT / clip_rel)
        B.strip(B.rec_file(rec), x["start"], min(dur, x["end"]), np.asarray(zones[rec]["vertices"], np.float32),
                OUT / "thumbnails" / f"{sid}.jpg")
        tg = ruby_tags(x["note"], light[rec])
        rows.append({"segment_id": sid, "clip_file": clip_rel, "thumbnail": f"thumbnails/{sid}.jpg",
                     "source": "multi_scan_review", "site": rec.split("_")[0], "recording": rec,
                     "recording_file": rec_info[rec]["file"], "lighting": light[rec],
                     "event_start_s": round(x["start"], 1), "event_end_s": round(x["end"], 1),
                     "clip_start_s": round(ca, 1), "clip_end_s": round(cb, 1), "label": rlab, "sublabel": rsub,
                     "sublabel_source": "relabel_page", "found_by": c["src"],
                     "tags": ";".join(sorted(tg)), "reviewer_note": x["note"], "vjepa_persist_score": "",
                     "yolo_stationary_s": "", "reviewer": RUBY, "label_v2": "", "sublabel_v2": ""})
        adjudicate(rows[-1], None, None)
        assert rows[-1]["label"] == lab
        changes["new"] += 1
        for s in v2:
            if s["recording"] == rec and float(s["event_start_s"]) < x["end"] and float(s["event_end_s"]) > x["start"]:
                ov = min(x["end"], float(s["event_end_s"])) - max(x["start"], float(s["event_start_s"]))
                overlaps.append((sid, s["segment_id"], round(ov, 1)))
        if k % 25 == 0:
            print(f"{k} new segments cut", flush=True)
    changes["overlap"] = len({o[0] for o in overlaps})

    rows.sort(key=lambda r: (r["recording"], float(r["event_start_s"])))
    for r in rows:
        r["flag_recommended"] = str(r["flag_recommended"]) if isinstance(r["flag_recommended"], bool) else r["flag_recommended"]
    fields = list(rows[0])
    (OUT / "annotations" / "segments.json").write_text(json.dumps(rows, indent=1))
    with open(OUT / "annotations" / "segments.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    ov_by = {}
    for a, b, d in overlaps:
        ov_by.setdefault(a, []).append(f"{b} ({d} s)")
    with open(OUT / "annotations" / "v3_changes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["segment_id", "change", "label_v2", "sublabel_v2", "sublabel_ruby", "label", "sublabel", "reviewer",
                    "reviewer_note", "adjudication_note", "overlaps_v2"])
        for r in rows:
            if r["reviewer"] == "original":
                continue
            ch = ("new" if r["source"] == "multi_scan_review" else "unsure_decided" if r["sublabel_v2"] == "unsure"
                  else "near_relabel" if r["sublabel_v2"] == "near_unspecified" else "adjudicated")
            w.writerow([r["segment_id"], ch, r["label_v2"], r["sublabel_v2"], r["sublabel_ruby"], r["label"], r["sublabel"],
                        r["reviewer"], r["reviewer_note"], r["adjudication_note"], "; ".join(ov_by.get(r["segment_id"], []))])
    (OUT / "README.md").write_text(readme(rows, changes))

    print(f"dataset: {OUT} ({len(rows)} segments) | changes {dict(changes)}")
    print("labels:", dict(Counter(r["label"] for r in rows)))
    print("overlaps:", overlaps)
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
