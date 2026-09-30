"""Score monitor output against hand-labelled ground truth.

Ground-truth JSON (one file per video)::

    {
      "video": "clip01.mp4",
      "duration": 32.7,
      "events": [
        {"start": 4.0, "end": 31.0, "label": "vehicle", "should_alarm": true,
         "note": "SUV stopped on the tracks"}
      ],
      "ignore": [[28.0, 33.0]]
    }

* ``should_alarm: true`` — a real obstruction (the monitor should alarm).
  ``false`` — a labelled *negative* situation worth tracking (e.g. a car
  waiting outside the zone); alarms overlapping it are false alarms tagged with
  its note.
* ``ignore`` — spans excluded from false-alarm counting (e.g. collision
  debris, camera cut).

Metrics: event recall, time-to-alarm (from ``start``; includes the configured
dwell threshold by design), false alarms, false alarms per hour, and
false-alarm seconds. Nobody in the literature reports false alarms per hour
on long normal-operation video; this is the number to grow a dataset for.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class AlarmSpan:
    event_id: int
    start: float
    end: float
    label: str


def load_alarms(events_path: str | Path) -> tuple[list[AlarmSpan], float]:
    """Alarm spans from an events.jsonl, plus the last timestamp seen."""
    spans: dict[int, AlarmSpan] = {}
    last_t = 0.0
    for line in Path(events_path).read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        last_t = max(last_t, rec["t"])
        if rec["type"] == "alarm":
            spans[rec["event_id"]] = AlarmSpan(rec["event_id"], rec["alarm_at"], rec["t"], rec["label"])
        elif rec["type"] == "event_end" and rec["event_id"] in spans:
            spans[rec["event_id"]].end = rec["ended"]
            spans[rec["event_id"]].label = rec["label"]
    return list(spans.values()), last_t


def _overlaps(a0, a1, b0, b1) -> bool:
    return a0 <= b1 and b0 <= a1


def score_video(events_path: str | Path, gt_path: str | Path, tolerance: float = 1.0,
                duration: float | None = None) -> dict:
    gt = json.loads(Path(gt_path).read_text())
    alarms, last_t = load_alarms(events_path)
    duration = duration or gt.get("duration") or last_t
    ignore = [tuple(x) for x in gt.get("ignore", [])]
    positives = [e for e in gt.get("events", []) if e.get("should_alarm", True)]
    negatives = [e for e in gt.get("events", []) if not e.get("should_alarm", True)]

    matched_alarms: set[int] = set()
    per_event = []
    for e in positives:
        hits = [a for a in alarms if _overlaps(a.start, a.end, e["start"] - tolerance, e["end"] + tolerance)]
        for a in hits:
            matched_alarms.add(a.event_id)
        latency = None
        if hits:
            first = min(a.start for a in hits)
            latency = max(0.0, first - e["start"])
        per_event.append({"start": e["start"], "end": e["end"], "label": e.get("label"),
                          "note": e.get("note"), "detected": bool(hits),
                          "time_to_alarm": None if latency is None else round(latency, 2),
                          "alarm_labels": sorted({a.label for a in hits})})

    false_alarms = []
    for a in alarms:
        if a.event_id in matched_alarms:
            continue
        if any(_overlaps(a.start, a.end, i0, i1) and a.start >= i0 - tolerance for i0, i1 in ignore):
            continue
        tag = next((n.get("note") or n.get("label") for n in negatives
                    if _overlaps(a.start, a.end, n["start"], n["end"])), None)
        false_alarms.append({"start": round(a.start, 2), "end": round(a.end, 2), "label": a.label, "negative": tag})

    hours = max(duration, 1e-6) / 3600.0
    detected = sum(p["detected"] for p in per_event)
    return {
        "video": gt.get("video", Path(gt_path).stem),
        "duration_s": round(duration, 1),
        "positives": len(positives),
        "detected": detected,
        "events": per_event,
        "false_alarms": false_alarms,
        "false_alarm_count": len(false_alarms),
        "false_alarm_seconds": round(sum(f["end"] - f["start"] for f in false_alarms), 2),
        "false_alarms_per_hour": round(len(false_alarms) / hours, 2),
    }


def aggregate(results: list[dict]) -> dict:
    seconds = sum(r["duration_s"] for r in results)
    pos = sum(r["positives"] for r in results)
    det = sum(r["detected"] for r in results)
    fa = sum(r["false_alarm_count"] for r in results)
    lat = [e["time_to_alarm"] for r in results for e in r["events"] if e["time_to_alarm"] is not None]
    return {
        "videos": len(results),
        "total_minutes": round(seconds / 60, 1),
        "positives": pos,
        "detected": det,
        "recall": None if pos == 0 else round(det / pos, 3),
        "mean_time_to_alarm": None if not lat else round(sum(lat) / len(lat), 2),
        "max_time_to_alarm": None if not lat else round(max(lat), 2),
        "false_alarms": fa,
        "false_alarms_per_hour": round(fa / max(seconds / 3600, 1e-6), 2),
        "false_alarm_seconds": round(sum(r["false_alarm_seconds"] for r in results), 1),
    }


def format_table(results: list[dict], summary: dict) -> str:
    lines = [f"{'video':<14}{'dur(s)':>8}{'pos':>5}{'det':>5}{'TTA(s)':>9}{'FA':>5}{'FA s':>7}  labels"]
    for r in results:
        tta = [e["time_to_alarm"] for e in r["events"] if e["time_to_alarm"] is not None]
        labels = ",".join(sorted({lab for e in r["events"] for lab in e["alarm_labels"]}))
        lines.append(f"{r['video']:<14}{r['duration_s']:>8.1f}{r['positives']:>5}{r['detected']:>5}"
                     f"{(f'{min(tta):.1f}' if tta else '-'):>9}{r['false_alarm_count']:>5}"
                     f"{r['false_alarm_seconds']:>7.1f}  {labels}")
    s = summary
    lines.append("-" * 60)
    lines.append(f"recall {s['detected']}/{s['positives']}"
                 f"  mean TTA {s['mean_time_to_alarm']}s  false alarms {s['false_alarms']}"
                 f" ({s['false_alarms_per_hour']}/h over {s['total_minutes']} min)")
    return "\n".join(lines)
