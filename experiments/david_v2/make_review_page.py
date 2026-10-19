"""E31 follow-up: a labelling page for the alerts of David's new pipeline that fall where nothing is labelled (v4).

Alerts (OCCUPIED_ALERT intervals) from both zone runs (rail zone only; rail + too-close areas) are merged (gaps <= 1 s),
and kept if they overlap no v4 segment (+-1 s). Ordered: vehicle alerts first, then debris, longest first. Same page
and keys as the earlier reviews (stop / near / moving / unsure + note); it saves david_v2_review_labels.json.

    .venv-vjepa/bin/python experiments/david_v2/make_review_page.py
Writes data/railwayvids_work/review_david_v2/ (index.html, candidates.json, img/)
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.argv = [sys.argv[0]]
sys.path.insert(0, str(ROOT / "experiments" / "railwayvids" / "dataset"))
sys.path.insert(0, str(ROOT / "experiments" / "railwayvids"))
from make_unlabelled_review import A, build, patch_for  # noqa: E402
import make_review as MR  # noqa: E402

D2 = ROOT / "data" / "david_v2"
DS = ROOT / "data" / "railway_crossing_stops_v4"


def main() -> int:
    segs = {}
    for s in csv.DictReader(open(DS / "annotations" / "segments.csv")):
        segs.setdefault(s["recording"], []).append((float(s["event_start_s"]), float(s["event_end_s"])))
    recs = sorted(p.stem for p in (D2 / "area").glob("*.json"))
    items = []
    for r in recs:
        ivs = []
        for zone in ("area", "rail"):
            for a in json.loads((D2 / zone / f"{r}.json").read_text())["alerts"]:
                ivs.append((a["start_s"], a["end_s"], a["cause"], zone))
        ivs.sort()
        merged = []
        for a, b, cause, zone in ivs:
            if merged and a - merged[-1]["end"] <= 1.0:
                m = merged[-1]; m["end"] = max(m["end"], b); m["causes"].add(cause); m["zones"].add(zone)
            else:
                merged.append({"start": a, "end": b, "causes": {cause}, "zones": {zone}})
        for m in merged:
            if any(A.overlaps(m["start"], m["end"], x, y, 1.0) for x, y in segs.get(r, [])):
                continue
            items.append({"recording": r, **m})
    items.sort(key=lambda m: ("vehicle" not in m["causes"], -(m["end"] - m["start"])))
    cl = {r: A.clusters(r, json.loads((A.WORK / "yolo_full" / f"{r}.json").read_text())["frames"]) for r in recs}
    cands = []
    for k, m in enumerate(items, 1):
        r = m["recording"]; site, name = r.split("_", 1)
        src = f"David v2: {' + '.join(sorted(m['causes']))} alert ({'both zones' if len(m['zones']) == 2 else m['zones'].pop() + ' zone only'})"
        cands.append({"id": f"d{k:03d}", "recording": r, "start": round(m["start"], 1), "end": round(m["end"], 1), "peak": 0,
                      "src": src, "patch": patch_for(r, m["start"], m["end"], cl[r]), "known": None, "known_clip": None,
                      "lighting": MR.lighting(r), "video": f"../../railwayvids/{site}/unclipped/{name}.MP4"})
    build(A.WORK / "review_david_v2", cands, "railwayvids-review-david-v2-v1", "david_v2_review_labels.json",
          "Alerts raised by <b>David's new pipeline</b> at moments that are <b>not in the dataset yet</b> (v4). Vehicle alerts come "
          "first, then debris alerts, longest first. Label with the written rule: <kbd>1</kbd> stopped on the tracks &gt; 3 s, "
          "<kbd>2</kbd> stopped near, not on (please note: past / on / behind the stop line, or just after the tracks), "
          "<kbd>3</kbd> moving / no stop (slow traffic, queues behind the stop line, cars driving through), <kbd>4</kbd> unsure. "
          "For debris alerts, please note what is there (object, shadow, headlights, rain, nothing). <kbd>Space</kbd> plays the "
          "snippet, <kbd>J</kbd>/<kbd>K</kbd> next / previous. Answers stay in this browser; <b>Save labels</b> when done.",
          meta_js="flagged by ${c.src}")
    print(len(cands), "items;", Counter(" + ".join(sorted(m["causes"])) for m in items), Counter(r.split("_")[0] for r in (m["recording"] for m in items)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
