"""Two review pages (same UI as the earlier reviews; answers kept in the browser, saved as JSON):

  review_unlabelled/      the flagged-but-unlabelled moments from find_unlabelled.py, most promising first
                          (YOLO-geometry or Gael flags, and items flagged by two sources, before V-JEPA-only ones)
                          -> unlabelled_review_labels.json   (choices: stop / near / moving / unsure + note)
  review_near_unspecified/ the 59 segments labelled "near" without a note, which cannot be scored yet
                          -> near_relabel_labels.json        (choices: on track / too close / safe / unsure + note)

    .venv-vjepa/bin/python experiments/railwayvids/dataset/make_unlabelled_review.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.argv = [sys.argv[0]]
sys.path.insert(0, str(ROOT / "experiments" / "railwayvids"))
sys.path.insert(0, str(ROOT / "experiments" / "railwayvids" / "geometry"))
import make_review as MR  # noqa: E402
import error_audit as A  # noqa: E402

TEMPLATE = (ROOT / "experiments" / "railwayvids" / "review_template.html").read_text()
SRC_NAMES = {"yolo_fix12": "YOLO geometry (new zones)", "gael_3s": "Gael's pipeline", "vjepa_020": "V-JEPA (weaker score)"}


def patch_for(rec, a, b, cl):
    """Red box: the stationary YOLO stop overlapping [a, b] if any, else the V-JEPA patch that changed most."""
    st = [c for c in cl if c["dur"] >= A.STAT and A.overlaps(c["start"], c["last"], a, b, 0)]
    if st:
        x1, y1, x2, y2 = max(st, key=lambda c: c["dur"])["box"]
        return [int(np.clip(y2 / 45 - 1, 0, 15)), int(np.clip((x1 + x2) / 2 / 80, 0, 15))]
    d = np.load(A.WORK / "scan" / f"{rec}.npz"); t = d["t"]; sel = (t >= a) & (t <= b)
    m = d["dist"][sel].mean(0) if sel.any() else d["dist"].mean(0)
    r, c = np.unravel_index(int(np.argmax(m)), m.shape)
    return [int(r), int(c)]


def build(out_dir, cands, key, download, intro, choices=None, meta_js=None):
    (out_dir / "img").mkdir(parents=True, exist_ok=True)
    MR.REVIEW = out_dir
    for c in cands:
        if not (out_dir / "img" / f"{c['id']}.jpg").exists():
            MR.frame_strip(c["recording"], c, out_dir / "img" / f"{c['id']}.jpg")
    page = TEMPLATE.replace('"railwayvids-review-v1"', f'"{key}"').replace("stop_candidate_labels.json", download)
    page = page.replace("/*CANDIDATES*/[]", json.dumps(cands)).replace("/*THRESHOLD*/0", '"-"')
    page = page.replace("/*MISSED*/[]", "[]").replace("/*SCANNED*/0", "23")
    old_intro = page[page.index('<p class="intro">'):page.index("</p>", page.index('<p class="intro">')) + 4]
    page = page.replace(old_intro, f'<p class="intro">{intro}</p>')
    page = page.replace("score ${c.peak.toFixed(2)}", meta_js or "flagged by ${c.src}")
    if choices:
        old = page[page.index("const CHOICES = "):page.index(";", page.index("const CHOICES = ")) + 1]
        page = page.replace(old, "const CHOICES = " + json.dumps(choices) + ";")
    (out_dir / "candidates.json").write_text(json.dumps(cands, indent=1))
    (out_dir / "index.html").write_text(page)
    print(f"{out_dir / 'index.html'}: {len(cands)} items")


def main() -> int:
    items = json.loads((A.WORK / "unlabelled" / "candidates.json").read_text())
    recs = sorted({x["recording"] for x in items})
    segs = list(csv.DictReader(open(A.DS / "annotations" / "segments.csv")))
    recs_all = sorted(set(recs) | {s["recording"] for s in segs if s["sublabel"] == "near_unspecified"})
    cl = {r: A.clusters(r, json.loads((A.WORK / "yolo_full" / f"{r}.json").read_text())["frames"]) for r in recs_all}

    prio = lambda x: (0 if (set(x["sources"]) & {"yolo_fix12", "gael_3s"}) else 1, -x["n_sources"], x["recording"], x["start"])
    cands = []
    for k, x in enumerate(sorted(items, key=prio), 1):
        site, name = x["recording"].split("_", 1)
        cands.append({"id": f"u{k:03d}", "recording": x["recording"], "start": x["start"], "end": x["end"], "peak": x["n_sources"],
                      "src": " + ".join(SRC_NAMES[s] for s in x["sources"]), "patch": patch_for(x["recording"], x["start"], x["end"], cl[x["recording"]]),
                      "known": None, "known_clip": None, "lighting": MR.lighting(x["recording"]),
                      "video": f"../../railwayvids/{site}/unclipped/{name}.MP4"})
    build(A.WORK / "review_unlabelled", cands, "railwayvids-review-unlabelled-v1", "unlabelled_review_labels.json",
          "Moments that one of our detectors flagged but that are <b>not in the dataset yet</b>. The most promising come first: "
          "flags from YOLO geometry with the new zones or from Gael's pipeline (a vehicle or object standing still on or next to the "
          "rails), then items flagged by V-JEPA with a weaker score than the earlier review. The red box marks where. "
          "Label as before: <kbd>1</kbd> stopped on tracks &gt; 3 s, <kbd>2</kbd> stopped near, not on (please add a note such as "
          "\"beyond the stop line\" or \"behind the stop line\"), <kbd>3</kbd> moving / no stop, <kbd>4</kbd> unsure; "
          "<kbd>Space</kbd> plays the snippet, <kbd>J</kbd>/<kbd>K</kbd> next/previous. Answers are kept in this browser; use "
          "<b>Save labels</b> when done (you can stop and continue later).")

    near = [s for s in segs if s["sublabel"] == "near_unspecified"]
    cands2 = []
    for s in near:
        r = s["recording"]; site, name = r.split("_", 1)
        a, b = float(s["event_start_s"]), float(s["event_end_s"])
        cands2.append({"id": s["segment_id"], "recording": r, "start": max(0.0, a - 1.0), "end": b + 1.0, "peak": 0,
                       "src": s["found_by"], "patch": patch_for(r, a, b, cl[r]), "known": None, "known_clip": None,
                       "lighting": s["lighting"], "video": f"../../railwayvids/{site}/unclipped/{name}.MP4"})
    build(A.WORK / "review_near_unspecified", cands2, "railwayvids-review-near-relabel-v1", "near_relabel_labels.json",
          "These clips are already labelled <b>near</b> (a vehicle stopped near the tracks), but without a note, so we cannot "
          "tell whether the stop was dangerous, and they are left out of every score. Please pick one: <kbd>1</kbd> on the tracks "
          "(any part over a rail), <kbd>2</kbd> too close (stopped past the stop line, next to the rails), <kbd>3</kbd> safe "
          "(waiting behind the stop line, or on another road), <kbd>4</kbd> unsure. <kbd>Space</kbd> plays the snippet.",
          choices=[["stop", "On the tracks", "1"], ["near", "Too close (past the stop line)", "2"],
                   ["moving", "Safe (behind the stop line / other road)", "3"], ["unsure", "Unsure", "4"]],
          meta_js="found by ${c.src}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
