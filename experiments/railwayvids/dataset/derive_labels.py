"""Derive sub-labels and condition tags from the reviewer's labels + free-text notes.

Rule-based keyword reading of the notes; every derived field is marked as derived so it
can be corrected by hand. Output: data/railwayvids_work/annotations_v2.json

Sources (reviewer labels are kept in this folder):
  vjepa_scan_review  candidates from the V-JEPA scan          (reviewer_labels_v1.json)
  yolo_scan_review   extra alarms of the YOLO-only system     (reviewer_labels_yolo_only_v1.json)
  original_clip      the original hand-labelled 11 s clips
"""
import json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "data" / "railwayvids_work"

def has(note, *words):
    return any(re.search(w, note) for w in words)

def sublabel(label, n):
    if label == "stop":
        if has(n, r"\bpart\b", r"forward", r"rear", r"almost on", r"overlap", r"intersect"):
            return "on_track_partial"           # some part of the vehicle fouls the track
        if has(n, r"complete(ly)? stop", r"stops comletely", r"stops completely"):
            return "on_track_full"
        if has(n, r"slow", r"2 sec", r"around 2", r"does not make a complete stop"):
            return "on_track_slow_long"         # crawling / ~2-3 s, reviewer still wants it flagged
        return "on_track_full"
    if label == "near":
        if has(n, r"just after the track", r"after the track"):
            return "near_exit_side"             # stopped just past the tracks
        if has(n, r"beyond the stop line", r"too close", r"flag", r"almost on", r"close to (it|the track)",
               r"potential danger", r"proximity", r"closer to the track", r"on the stop line"):
            return "near_foul_zone"             # past the stop line / too close to the rails
        if has(n, r"before the stop line"):
            return "near_behind_stop_line"      # waiting where it should: safe
        return "near_unspecified"
    if label == "moving":
        if has(n, r"turn(ing)? right", r"not the road crossing"):
            return "moving_cross_road"
        if has(n, r"slow", r"short stop", r"almost makes a complete stop", r"couple of sec"):
            return "moving_slow_or_brief_stop"
        return "moving_normal"
    return "unsure"

def tags(n, lighting):
    t = {lighting}
    if has(n, r"severe weather", r"\brain", r"\bwind"): t.add("severe_weather")
    if has(n, r"shak", r"unstable"): t.add("camera_shake")
    if has(n, r"debris", r"carton", r"cones?\b", r"leaves"): t.add("debris")
    if has(n, r"occlud"): t.add("occlusion")
    if has(n, r"barely visible", r"visible a bit", r"part of (the )?previo"): t.add("partial_visibility")
    if has(n, r"\bbus\b", r"long tail", r"large truck"): t.add("large_vehicle")
    if has(n, r"turn(ing)? (left|right)", r"to turn"): t.add("turning")
    if has(n, r"starts? moving", r"start moving"): t.add("stop_ends_in_segment")
    if has(n, r"flag"): t.add("reviewer_says_flag")
    return sorted(t)

def main():
    here = Path(__file__).resolve().parent
    out = []
    for labels_file, cand_file, source in (
            ("reviewer_labels_v1.json", WORK / "review" / "candidates.json", "vjepa_scan_review"),
            ("reviewer_labels_yolo_only_v1.json", WORK / "review_yolo_only" / "candidates.json", "yolo_scan_review")):
        rev = json.loads((here / labels_file).read_text())["labels"]
        cand = {c["id"]: c for c in json.loads(cand_file.read_text())}
        for r in rev:
            c = cand[r["id"]]; n = (r.get("note") or "").lower()
            out.append({"id": r["id"], "source": source, "recording": r["recording"],
                        "site": r["recording"].split("_")[0],
                        "start": c["start"] if source == "yolo_scan_review" else r["start"],
                        "end": c["end"] if source == "yolo_scan_review" else r["end"],
                        "label": r["label"], "sublabel_derived": sublabel(r["label"], n) if r["label"] != "unsure" else "unsure",
                        "tags_derived": tags(n, c["lighting"]), "note": r.get("note", ""),
                        "vjepa_score": r["score"] if source == "vjepa_scan_review" else None,
                        "yolo_stationary_s": round(c["peak"], 1) if source == "yolo_scan_review" else None,
                        "lighting": c["lighting"]})
    # the original labelled clips, in the same schema
    src = json.loads((ROOT / "experiments" / "railwayvids" / "clip_sources.json").read_text())
    dup = {f"bicentennial/normal/clip{k}.mp4" for k in (7, 8, 9, 10)}
    for s in src:
        if s["clip"] in dup: continue
        rec = s["source"].replace("/unclipped/", "_")[:-4]
        kind = "ontracks" if "/ontracks/" in s["clip"] else "normal"
        out.append({"id": s["clip"].replace("/", "_")[:-4], "source": "original_clip", "original_file": s["clip"],
                    "recording": rec, "site": rec.split("_")[0], "start": s["start_in_source"],
                    "end": round(s["start_in_source"] + s["duration"], 1),
                    "label": "stop" if kind == "ontracks" else "moving",
                    "sublabel_derived": "on_track_full" if kind == "ontracks" else "moving_normal",
                    "tags_derived": [], "note": "", "vjepa_score": None, "yolo_stationary_s": None, "lighting": None})
    (WORK / "annotations_v2.json").write_text(json.dumps(out, indent=1))
    return out

if __name__ == "__main__":
    import collections
    out = main()
    rev = [o for o in out if o["source"] != "original_clip"]
    print("sub-labels (reviewed candidates):")
    for k, v in sorted(collections.Counter((o["label"], o["sublabel_derived"]) for o in rev).items()):
        print(f"  {k[0]:7s} {k[1]:28s} {v}")
    print("tags:", dict(collections.Counter(t for o in rev for t in o["tags_derived"]).most_common()))
