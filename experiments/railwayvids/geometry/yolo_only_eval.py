"""YOLO-only vs. V-JEPA + YOLO, on the full 3.8 h.

YOLO-only : YOLO11n on every recording (5 fps); a box that stays in place (IoU >= 0.5 with its
            first position, gaps <= 1 s) for >= 3 s with its footprint on the rail band (merged
            policy: or within 0.75 box-heights) raises an alarm.
Combined  : the same alarms, kept only if they overlap a V-JEPA candidate (stage-1 gate).

Scored against the labelled segments (reviewed candidates + original clips). YOLO-only alarms
that fall outside every labelled segment are unlabelled footage: they are written to a review
page (data/railwayvids_work/review_yolo_only/index.html) so they can be judged.

    .venv-vjepa/bin/python experiments/railwayvids/geometry/yolo_only_eval.py [--review]
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORK = ROOT / "data" / "railwayvids_work"
DS = ROOT / "data" / "railway_crossing_stops_v1"
MAKE_REVIEW = "--review" in sys.argv
sys.argv = [sys.argv[0]]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from evaluate_policies import CLASS3, iou, zone  # noqa: E402

STATIONARY_S, CLOSE, MIN_IOU, MAX_GAP, TOL = 3.0, 0.75, 0.5, 1.0, 1.0
HOURS = 226.2 / 60


def events_for(rec: str) -> list[dict]:
    """Stationary vehicles over the whole recording, with footprint geometry."""
    m, dt, *_ = zone(rec)
    frames = json.loads((WORK / "yolo_full" / f"{rec}.json").read_text())["frames"]
    active, done = [], []
    for fr in frames:
        t = fr["t"]
        still = []
        for c in active:
            (still if t - c["last"] <= MAX_GAP else done).append(c)
        active = still
        for x1, y1, x2, y2, cls, conf in fr["boxes"]:
            if cls == "person":
                continue
            b = np.array([x1, y1, x2, y2])
            best, best_iou = None, MIN_IOU
            for c in active:
                v = iou(c["anchor"], b)
                if v >= best_iou:
                    best, best_iou = c, v
            if best is None:
                active.append({"anchor": b, "start": t, "last": t, "boxes": [b]})
            else:
                best["last"] = t
                best["boxes"].append(b)
    done += active
    out = []
    for c in done:
        dur = c["last"] - c["start"]
        if dur < STATIONARY_S:
            continue
        x1, y1, x2, y2 = np.median(np.stack(c["boxes"]), axis=0)
        fh = y2 - y1
        fy1 = int(np.clip(y2 - 0.25 * fh, 0, 719)); fy2 = int(np.clip(y2, fy1 + 1, 720))
        fx1 = int(np.clip(x1, 0, 1279)); fx2 = int(np.clip(x2, fx1 + 1, 1280))
        overlap = float((m[fy1:fy2, fx1:fx2] > 0).mean())
        dist = float(dt[fy1:fy2, fx1:fx2].min()) / max(1.0, fh)
        kind = "on" if overlap >= 0.05 else ("close" if dist <= CLOSE else None)
        if kind:
            out.append({"recording": rec, "start": c["start"], "end": c["last"], "alarm_at": c["start"] + STATIONARY_S,
                        "kind": kind, "box": [float(x1), float(y1), float(x2), float(y2)], "dur": dur})
    return out


def merge(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1] + 1.0:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def overlaps(a0, a1, b0, b1, tol=0.0) -> bool:
    return a0 <= b1 + tol and b0 <= a1 + tol


def main() -> int:
    segs = list(csv.DictReader(open(DS / "annotations" / "segments.csv")))
    cands = json.loads((WORK / "review" / "candidates.json").read_text())
    recs = sorted(p.stem for p in (WORK / "yolo_full").glob("*.json"))
    events = {r: events_for(r) for r in recs}
    lines = [f"recordings: {len(recs)} ({HOURS:.1f} h)"]
    extras_all = {}
    for policy, kinds, posset in (("merged (on track OR too close)", {"on", "close"}, {"on_track", "too_close"}),
                                  ("three-level, ALARM = on track", {"on"}, {"on_track"})):
        alarms = {"YOLO only": {}, "V-JEPA + YOLO": {}}
        for r in recs:
            iv = merge([(e["alarm_at"], e["end"]) for e in events[r] if e["kind"] in kinds])
            alarms["YOLO only"][r] = iv
            cr = [(c["start"], c["end"]) for c in cands if c["recording"] == r]
            alarms["V-JEPA + YOLO"][r] = [x for x in iv if any(overlaps(x[0], x[1], a, b) for a, b in cr)]
        lines += ["", f"== {policy}",
                  f"{'system':15s} {'alarms/h':>9s} {'recall (labelled positives)':>28s} {'FA on labelled negatives':>25s} {'alarms in unlabelled footage':>30s}"]
        for system, al in alarms.items():
            pos = neg = hit = fa = 0
            labelled_spans = {}
            for s in segs:
                r = s["recording"]
                if r not in al:
                    continue
                a, b = float(s["event_start_s"]), float(s["event_end_s"])
                labelled_spans.setdefault(r, []).append((a, b))
                cls = CLASS3.get(s["sublabel"])
                if cls is None:
                    continue
                fired = any(overlaps(x[0], x[1], a, b, TOL) for x in al[r])
                if cls in posset:
                    pos += 1; hit += fired
                else:
                    neg += 1; fa += fired
            extras = [(r, x) for r in al for x in al[r]
                      if not any(overlaps(x[0], x[1], a, b, TOL) for a, b in labelled_spans.get(r, []))]
            n_alarms = sum(len(v) for v in al.values())
            lines.append(f"{system:15s} {n_alarms / HOURS:9.1f} {f'{hit}/{pos} = {hit / max(1, pos):.2f}':>28s} "
                         f"{f'{fa}/{neg} = {fa / max(1, neg):.2f}':>25s} {f'{len(extras)} ({len(extras) / HOURS:.1f}/h)':>30s}")
            if system == "YOLO only":
                extras_all[policy] = extras
    text = "\n".join(lines)
    print(text)
    (HERE / "yolo_only_results.txt").write_text(text + "\n")

    if MAKE_REVIEW:
        build_review(extras_all["merged (on track OR too close)"], events)
    return 0


def build_review(extras, events) -> None:
    """Review page for YOLO-only alarms in unlabelled footage (same UI as the first review)."""
    import cv2
    from make_review import REVIEW as _R, frame_strip, lighting  # noqa: F401
    import make_review
    out = WORK / "review_yolo_only"
    (out / "img").mkdir(parents=True, exist_ok=True)
    make_review.REVIEW = out
    cands = []
    for k, (rec, (a, b)) in enumerate(sorted(extras), 1):
        ev = max((e for e in events[rec] if overlaps(e["alarm_at"], e["end"], a, b)), key=lambda e: e["dur"])
        x1, y1, x2, y2 = ev["box"]
        site, name = rec.split("_", 1)
        c = {"id": f"y{k:03d}", "recording": rec, "start": max(0.0, ev["start"] - 1.0), "end": ev["end"] + 1.0,
             "peak": ev["dur"], "patch": [int(np.clip(y2 / 45 - 1, 0, 15)), int(np.clip((x1 + x2) / 2 / 80, 0, 15))],
             "known": None, "known_clip": None, "lighting": lighting(rec),
             "video": f"../../railwayvids/{site}/unclipped/{name}.MP4", "kind": ev["kind"]}
        frame_strip(rec, c, out / "img" / f"{c['id']}.jpg")
        cands.append(c)
    page = (HERE.parent / "review_template.html").read_text()
    page = page.replace('"railwayvids-review-v1"', '"railwayvids-review-yolo-only-v1"')
    page = page.replace("score ${c.peak.toFixed(2)}", "stationary ${c.peak.toFixed(0)} s")
    page = page.replace("stop_candidate_labels.json", "yolo_only_labels.json")
    page = page.replace("/*CANDIDATES*/[]", json.dumps(cands)).replace("/*THRESHOLD*/0", '"YOLO-only"')
    page = page.replace("/*MISSED*/[]", "[]").replace("/*SCANNED*/0", "23")
    page = page.replace("Each candidate is a stretch where some part of the danger zone (yellow outline) stayed different from this camera's\n    normal view for at least 3 s; the red box marks where.",
                        "Each item is an alarm the YOLO-only system raised in footage that was not labelled before: a vehicle that stood\n    still for at least 3 s on or within reach of the rail band (yellow); the red box marks where its footprint is.")
    (out / "candidates.json").write_text(json.dumps(cands, indent=1))
    (out / "index.html").write_text(page)
    print(f"review page: {out / 'index.html'} ({len(cands)} items)")


if __name__ == "__main__":
    raise SystemExit(main())
