"""E11 analysis: YOLO geometry alarms, with and without the VLM verifier.

Each alarm is matched to the labelled segments of railway_crossing_stops_v2 (overlap, 1 s tolerance):
  real  overlaps an on-track or too-close segment     false  overlaps only safe segments
  unlabelled  overlaps no scored segment (left out of precision)
Recall is over the known real events (scored on-track / too-close segments).

  suppress   alarms the VLM rejects are dropped
  downgrade  rejected alarms stay, at low priority (recall unchanged; we count what gets downgraded)

    .venv-vlm/bin/python experiments/vlm/analyze_verifier.py
Writes experiments/vlm/verifier_results.md
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RES = ROOT / "data" / "vlm_runs" / "Qwen3-VL-8B-Instruct-4bit" / "verifier.jsonl"
DS = ROOT / "data" / "railway_crossing_stops_v2"
HOURS = 226.2 / 60
CLS = {"on_track_full": "on_track", "on_track_partial": "on_track", "on_track_slow_long": "on_track",
       "near_foul_zone": "too_close", "near_exit_side": "too_close", "near_behind_stop_line": "safe",
       "moving_normal": "safe", "moving_slow_or_brief_stop": "safe", "moving_cross_road": "safe"}


def overlaps(a0, a1, b0, b1, tol=1.0):
    return a0 <= b1 + tol and b0 <= a1 + tol


def main() -> int:
    al = [json.loads(l) for l in RES.read_text().splitlines()]
    segs = [{"recording": s["recording"], "start": float(s["event_start_s"]), "end": float(s["event_end_s"]),
             "cls": CLS.get(s["sublabel"])} for s in csv.DictReader(open(DS / "annotations" / "segments.csv"))]
    pos = [s for s in segs if s["cls"] in ("on_track", "too_close")]
    for a in al:
        hit = {s["cls"] for s in segs if s["recording"] == a["recording"] and overlaps(a["start"], a["end"], s["start"], s["end"])}
        a["truth"] = "real" if hit & {"on_track", "too_close"} else ("false" if "safe" in hit else "unlabelled")
        a["truth_cls"] = "on_track" if "on_track" in hit else ("too_close" if "too_close" in hit else None)
        a["confirmed"] = a.get("confirm") is True

    def score(kept):
        tp = sum(a["truth"] == "real" for a in kept); fp = sum(a["truth"] == "false" for a in kept)
        caught = sum(any(a["recording"] == e["recording"] and overlaps(a["start"], a["end"], e["start"], e["end"]) for a in kept)
                     for e in pos)
        return tp, fp, caught

    n = Counter(a["truth"] for a in al)
    L = ["# E11: VLM as verifier and describer of YOLO-geometry alarms", "",
         f"Geometry alarms (E8, merged policy, 3.8 h): **{len(al)}**: real {n['real']}, false {n['false']}, "
         f"unlabelled {n['unlabelled']}. Known real events: {len(pos)}.", "",
         "## How the VLM judged the alarms", "",
         "| Alarm truth | n | VLM confirmed | VLM rejected |", "|---|---|---|---|"]
    for t in ("real", "false", "unlabelled"):
        g = [a for a in al if a["truth"] == t]
        c = sum(a["confirmed"] for a in g)
        L.append(f"| {t} | {len(g)} | {c} ({c / max(1, len(g)):.0%}) | {len(g) - c} ({(len(g) - c) / max(1, len(g)):.0%}) |")
    L.append("")

    L += ["## Policies", "", "| System | Alarms/h | Real/h | False/h | Precision | Recall (known events) | Real alarms lost or downgraded |",
          "|---|---|---|---|---|---|---|"]
    for name, kept in (("Geometry alone (E8)", al), ("Geometry + VLM, veto suppresses", [a for a in al if a["confirmed"]])):
        tp, fp, caught = score(kept)
        lost = sum(a["truth"] == "real" and not a["confirmed"] for a in al) if "VLM" in name else 0
        L.append(f"| {name} | {len(kept) / HOURS:.1f} | {tp / HOURS:.1f} | {fp / HOURS:.1f} | {tp / max(1, tp + fp):.2f} | "
                 f"{caught}/{len(pos)} = {caught / len(pos):.2f} | {lost} |")
    tp, fp, caught = score(al)
    down_real = sum(a["truth"] == "real" and not a["confirmed"] for a in al)
    down_false = sum(a["truth"] == "false" and not a["confirmed"] for a in al)
    L.append(f"| Geometry + VLM, veto downgrades | {len(al) / HOURS:.1f} (high priority {sum(a['confirmed'] for a in al) / HOURS:.1f}) | "
             f"{tp / HOURS:.1f} | {fp / HOURS:.1f} | {tp / max(1, tp + fp):.2f} | {caught}/{len(pos)} = {caught / len(pos):.2f} | "
             f"{down_real} downgraded (and {down_false} false alarms downgraded) |")
    L.append("")

    L += ["## Position answers vs truth (labelled real alarms)", "", "| Truth | n | over_rails | next_to_rails | away_from_rails | other |", "|---|---|---|---|---|---|"]
    for t in ("on_track", "too_close"):
        g = [a for a in al if a["truth_cls"] == t]
        c = Counter(a.get("position") for a in g)
        L.append(f"| {t} | {len(g)} | {c['over_rails']} | {c['next_to_rails']} | {c['away_from_rails']} | "
                 f"{len(g) - c['over_rails'] - c['next_to_rails'] - c['away_from_rails']} |")
    stopped = Counter((a["truth"], a.get("vehicle_stopped")) for a in al)
    L += ["", f"`vehicle_stopped` = true on {stopped[('real', True)]}/{n['real']} real and {stopped[('false', True)]}/{n['false']} false alarms "
              "(the geometry rule only alarms on vehicles that stood still >= 3 s).", "",
          f"Mean seconds per alarm: {sum(a['seconds'] for a in al) / len(al):.1f}. Unparseable answers: "
          f"{sum(a.get('confirm') is None for a in al)}.", "",
          "## Example descriptions (for the operator)", ""]
    for t in ("real", "false"):
        for a in [a for a in al if a["truth"] == t][:5]:
            L.append(f"- [{t}, {a['truth_cls'] or 'safe'}, VLM {'confirmed' if a['confirmed'] else 'rejected'}] "
                     f"{a['recording']} @ {a['start']:.0f}s: {a.get('vehicle_type', '')}: {a.get('description', '')}")
    text = "\n".join(L)
    print(text)
    (HERE / "verifier_results.md").write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
