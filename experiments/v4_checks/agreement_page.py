"""Tier 1 #5: blind second labelling of 20 clips that R. Gonzalez labelled (v4), to measure reviewer agreement.

Sample (seed 7): from v4 rows whose final label is Ruby's (reviewer = R. Gonzalez, not adjudicated), stratified by her
class: up to 4 on the tracks, 8 too close, 8 safe. Her label is NOT shown on the page. Choices as in the near relabel:
on the tracks / too close / safe / unsure.

    .venv-vjepa/bin/python experiments/v4_checks/agreement_page.py           # build the page
    .venv-vjepa/bin/python experiments/v4_checks/agreement_page.py --score   # after data/agreement_labels.json is saved
Writes data/railwayvids_work/review_agreement_20/ (page + key.json)
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCORE = "--score" in sys.argv
sys.argv = [sys.argv[0]]
sys.path.insert(0, str(ROOT / "experiments" / "railwayvids" / "dataset"))
sys.path.insert(0, str(ROOT / "experiments" / "railwayvids"))
from make_unlabelled_review import A, build, patch_for  # noqa: E402
import make_review as MR  # noqa: E402

DS = ROOT / "data" / "railway_crossing_stops_v4"
OUTDIR = A.WORK / "review_agreement_20"
CLS = {"stop": "on", "near": "close", "moving": "safe"}


def cls_of(sub):
    return "on" if sub in A.ON else "close" if sub in A.CLOSE_SUB else "safe" if sub in A.SAFE else None


def main() -> int:
    if SCORE:
        return score()
    rows = [r for r in csv.DictReader(open(DS / "annotations" / "segments.csv"))
            if r["reviewer"] == "R. Gonzalez" and cls_of(r["sublabel"])]
    rng = np.random.default_rng(7)
    pick = []
    for c, n in (("on", 4), ("close", 8), ("safe", 8)):
        pool = [r for r in rows if cls_of(r["sublabel"]) == c]
        pick += [pool[i] for i in rng.choice(len(pool), min(n, len(pool)), replace=False)]
    rng.shuffle(pick)
    cl = {}
    cands, key = [], {}
    for k, r in enumerate(pick, 1):
        rec = r["recording"]
        if rec not in cl:
            cl[rec] = A.clusters(rec, json.loads((A.WORK / "yolo_full" / f"{rec}.json").read_text())["frames"])
        a, b = float(r["event_start_s"]), float(r["event_end_s"])
        site, name = rec.split("_", 1)
        iid = f"a{k:02d}"
        cands.append({"id": iid, "recording": rec, "start": a, "end": b, "peak": 0, "src": "second review",
                      "patch": patch_for(rec, a, b, cl[rec]), "known": None, "known_clip": None,
                      "lighting": r["lighting"], "video": f"../../railwayvids/{site}/unclipped/{name}.MP4"})
        key[iid] = {"segment_id": r["segment_id"], "ruby": cls_of(r["sublabel"]), "sublabel": r["sublabel"]}
    build(OUTDIR, cands, "railwayvids-review-agreement-v1", "agreement_labels.json",
          "A second, independent look at 20 clips that are already labelled (their label is hidden). Please label them as "
          "you would from scratch, using the written rule: <kbd>1</kbd> on the tracks (any part over a rail), <kbd>2</kbd> too "
          "close (stopped past the stop line, next to the rails, either side of the tracks, even when waiting for the light), "
          "<kbd>3</kbd> safe (behind the stop line, moving through, or on the cross road away from the rails), <kbd>4</kbd> unsure. "
          "<kbd>Space</kbd> plays the snippet. <b>Save labels</b> when done.",
          choices=[["stop", "On the tracks", "1"], ["near", "Too close (past the stop line)", "2"],
                   ["moving", "Safe (behind the stop line / moving / other road)", "3"], ["unsure", "Unsure", "4"]],
          meta_js="second review")
    (OUTDIR / "key.json").write_text(json.dumps(key, indent=1))
    from collections import Counter
    print(Counter(v["ruby"] for v in key.values()))
    return 0


def score() -> int:
    key = json.loads((OUTDIR / "key.json").read_text())
    mine = {x["id"]: CLS.get(x["label"]) for x in json.load(open(ROOT / "data" / "agreement_labels.json"))["labels"]}
    pairs = [(key[i]["ruby"], mine[i]) for i in key if mine.get(i)]
    from sklearn.metrics import cohen_kappa_score
    a = np.mean([x == y for x, y in pairs])
    ab = np.mean([(x == "safe") == (y == "safe") for x, y in pairs])
    print(f"{len(pairs)} clips: 3-class agreement {a:.0%}, kappa {cohen_kappa_score(*zip(*pairs)):.2f}; "
          f"alarm-worthy vs safe agreement {ab:.0%}")
    for i in key:
        if mine.get(i) and mine[i] != key[i]["ruby"]:
            print(f"  {i} {key[i]['segment_id']}: Ruby {key[i]['ruby']}, second review {mine[i]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
