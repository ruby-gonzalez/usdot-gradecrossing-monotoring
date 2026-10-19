"""E13 analysis: Gael's pipeline vs YOLO geometry on the railwayvids recordings, scored on railway_crossing_stops_v2.

Alarm intervals come from the per-frame logs of run_gael.py (frames in ALARM, merged across gaps <= 1 s).
Scoring is the E8 scoring, applied to both systems with the same code:
  clip level   a labelled clip is "alarmed" if an alarm interval overlaps its event (1 s tolerance)
  continuous   alarms/h; an alarm is real if it overlaps a positive clip, false if it overlaps only
               negative clips, unlabelled otherwise; recall over the positive clips
Classes: on track = on_track_*; too close = near_foul_zone, near_exit_side; safe = the rest of the
scored sub-labels; near_unspecified is never scored. The 6 `unsure` clips are (a) excluded,
(b) counted as alarm-worthy, (c) counted as not alarm-worthy.

Offline variants re-run Gael's dwell counter on the logged tracks (no new SuBSENSE / tracking):
dwell time in seconds, and the rule that makes a track "in the zone" (his foot point, our footprint
overlap, or footprint on / within 0.75 box-heights for the merged policy).

    .venv-vjepa/bin/python experiments/gael_eval/analyze_gael.py [--tags default wide]
Writes experiments/gael_eval/gael_results.md and figures in experiments/gael_eval/
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from pipelines.common.geometry import Zone  # noqa: E402

sys.argv_saved = sys.argv
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dsconfig import DS as _DS, TAG as _TAG, tagged  # noqa: E402
DS = _DS
LOGS = ROOT / "data" / "gael_eval"
ZONES = ROOT / "experiments" / "railwayvids" / "zones"
TOL, GAP = 1.0, 1.0
LIMIT: dict = {}                                     # recording -> seconds analysed (partial runs)
ON = {"on_track_full", "on_track_partial", "on_track_slow_long"}
CLOSE = {"near_foul_zone", "near_exit_side"}
SAFE = {"near_behind_stop_line", "moving_normal", "moving_slow_or_brief_stop", "moving_cross_road"}


def overlaps(a0, a1, b0, b1, tol=0.0):
    return a0 <= b1 + tol and b0 <= a1 + tol


def merge(iv):
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1] + GAP:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def load(tag, rec):
    """Reads a finished log, or the part of a running one that is already on disk."""
    frames, head = [], None
    try:
        with gzip.open(LOGS / tag / f"{rec}.jsonl.gz", "rt") as f:
            head = json.loads(f.readline())
            for line in f:
                try:
                    frames.append(json.loads(line))
                except json.JSONDecodeError:
                    break
    except (EOFError, OSError, ValueError):          # still being written: keep what was read
        pass
    return head, frames


def runs(times, flags):
    iv, start = [], None
    for t, a in zip(times, flags):
        if a and start is None:
            start = t
        if not a and start is not None:
            iv.append((start, t)); start = None
    if start is not None:
        iv.append((start, times[-1]))
    return merge(iv)


def recompute(frames, zone, rule, n_frames, close=0.75):
    """Gael's dwell counter (consecutive frames per track id, reset when the condition fails, dropped when
    the id is not reported) with a chosen 'in the zone' rule. Returns per-frame alarm flags."""
    dwell, out, cache = {}, [], {}
    for fr in frames:
        seen = set()
        for tid, l, t, r, b, _d, inside in fr["tracks"]:
            seen.add(tid)
            if rule == "foot":
                cond = bool(inside)
            else:
                key = (round(l), round(t), round(r), round(b))
                if key not in cache:
                    cache[key] = zone.relation((l, t, r, b))
                ov, dist = cache[key]
                cond = ov >= 0.05 if rule == "footprint" else (ov >= 0.05 or dist <= close)
            dwell[tid] = dwell.get(tid, 0) + 1 if cond else 0
        for tid in set(dwell) - seen:
            del dwell[tid]
        out.append(any(v >= n_frames for v in dwell.values()))
    return out


def segments():
    segs = []
    for s in csv.DictReader(open(DS / "annotations" / "segments.csv")):
        sub = s["sublabel"]
        cls = "on" if sub in ON else "close" if sub in CLOSE else "safe" if sub in SAFE else ("unsure" if sub == "unsure" else None)
        segs.append({"id": s["segment_id"], "recording": s["recording"], "site": s["site"], "lighting": s["lighting"],
                     "start": float(s["event_start_s"]), "end": float(s["event_end_s"]), "cls": cls, "sub": sub,
                     "tags": s["tags"], "note": s["reviewer_note"], "source": s["source"]})
    return segs


def truth(seg, policy, unsure):
    """True / False / None (not scored)."""
    c = seg["cls"]
    if c == "unsure":
        return {"excluded": None, "as_alarm": True, "as_no_alarm": False}[unsure]
    if c is None:
        return None
    return c == "on" if policy == "on" else c in ("on", "close")


def clip_metrics(alarms, segs, policy, unsure):
    tp = fp = fn = tn = 0
    for s in segs:
        y = truth(s, policy, unsure)
        if y is None:
            continue
        p = any(overlaps(a, b, s["start"], s["end"], TOL) for a, b in alarms.get(s["recording"], []))
        tp += y and p; fn += y and not p; fp += (not y) and p; tn += (not y) and not p
    rec, prec = tp / max(1, tp + fn), tp / max(1, tp + fp)
    return {"n": tp + fp + fn + tn, "tp": tp, "fp": fp, "fn": fn, "tn": tn, "recall": rec, "precision": prec,
            "F1": 2 * rec * prec / max(1e-9, rec + prec), "FA": fp / max(1, fp + tn)}


def continuous(alarms, segs, policy, unsure, hours):
    real = false = unl = 0
    for r, iv in alarms.items():
        for a, b in iv:
            ys = {truth(s, policy, unsure) for s in segs if s["recording"] == r and overlaps(a, b, s["start"], s["end"], TOL)} - {None}
            if True in ys:
                real += 1
            elif False in ys:
                false += 1
            else:
                unl += 1
    n = sum(len(v) for v in alarms.values())
    return {"alarms_h": n / hours, "false_h": false / hours, "unl_h": unl / hours, "precision": real / max(1, real + false)}


def yolo_alarms(policy):
    sys.argv = [sys.argv[0]]
    sys.path.insert(0, str(ROOT / "experiments" / "railwayvids" / "geometry"))
    from yolo_only_eval import events_for
    kinds = {"on"} if policy == "on" else {"on", "close"}
    out = {}
    for p in sorted((ROOT / "data" / "railwayvids_work" / "yolo_full").glob("*.json")):
        out[p.stem] = merge([(e["alarm_at"], e["end"]) for e in events_for(p.stem) if e["kind"] in kinds])
    if LIMIT:
        out = {r: [(a, min(b, LIMIT[r])) for a, b in v if a <= LIMIT[r]] for r, v in out.items() if r in LIMIT}
    return out


def fmt(m):
    return f"{m['F1']:.2f} | {m['recall']:.2f} ({m['tp']}/{m['tp'] + m['fn']}) | {m['precision']:.2f} | {m['FA']:.2f}"


def diagnose(seg, frames, fps, zone_poly, min_area, max_area):
    """Where in Gael's chain an alarm-worthy clip gets lost (frames inside the event window)."""
    import cv2
    poly = np.asarray(zone_poly, np.int32)
    F = [f for f in frames if seg["start"] <= f["t"] <= seg["end"]]
    if not F:
        return None
    fg = ok = big = small = trk = 0
    maxd = 0
    for f in F:
        inz = [bl for bl in f["blobs"] if cv2.pointPolygonTest(poly, (bl[0] + bl[2] / 2, bl[1] + bl[3]), False) >= 0
               or cv2.pointPolygonTest(poly, (bl[0] + bl[2] / 2, bl[1] + bl[3] / 2), False) >= 0]
        fg += bool(inz)
        ok += any(min_area <= bl[4] <= max_area for bl in inz)
        big += bool(inz) and all(bl[4] > max_area for bl in inz if bl[4] >= min_area) and any(bl[4] > max_area for bl in inz)
        small += bool(inz) and all(bl[4] < min_area for bl in inz)
        ins = [d for *_x, d, inside in f["tracks"] if inside]
        trk += bool(ins)
        maxd = max([maxd] + ins)
    n = len(F)
    r = {"n": n, "fg": fg / n, "pass": ok / n, "too_big": big / n, "too_small": small / n, "track_in": trk / n,
         "max_dwell_s": maxd / fps, "zone_fg": float(np.mean([f["zone_fg"] for f in F]))}
    if r["fg"] < 0.2:
        r["stage"] = "1 not foreground (absorbed / not seen by SuBSENSE)"
    elif r["pass"] < 0.2:
        r["stage"] = "2 blob outside the area limits (" + ("too big" if r["too_big"] >= r["too_small"] else "too small") + ")"
    elif r["track_in"] < 0.2:
        r["stage"] = "3 no confirmed track with its foot point in the zone"
    else:
        r["stage"] = "4 track in the zone, but dwell never reached the limit"
    return r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="*", default=["default"])
    ap.add_argument("--partial", action="store_true", help="also use recordings still running (scored up to where they are)")
    args = ap.parse_args()
    segs = segments()
    recs = [r.strip() for r in open(LOGS / "recordings.txt") if r.strip()]
    data, hours = {}, {}
    for tag in args.tags:
        data[tag] = {}
        for r in recs:
            if (LOGS / tag / f"{r}.done").exists() or (args.partial and (LOGS / tag / f"{r}.jsonl.gz").exists()):
                head, fr = load(tag, r)
                if head and len(fr) > 300:
                    data[tag][r] = (head, fr)
    base = args.tags[0]
    done = sorted(data[base])
    hrs = sum(len(data[base][r][1]) / data[base][r][0]["fps"] for r in done) / 3600
    t_end = {r: data[base][r][1][-1]["t"] for r in done}
    segs_done = [s for s in segs if s["recording"] in done and s["end"] <= t_end[s["recording"]] - 2.0]
    LIMIT.update(t_end)
    zones = {r: Zone.load(ZONES / f"{r}.json", (1280, 720)) for r in done}
    L = [f"# E13: Gael's pipeline (real SuBSENSE + blobs + DeepSORT + foot-point dwell) on railwayvids", "",
         f"Recordings analysed: {len(done)}/{len(recs)} ({hrs:.2f} h{', partly processed runs included' if args.partial else ''}). Labelled clips on them: {len(segs_done)} "
         f"(on track {sum(s['cls'] == 'on' for s in segs_done)}, too close {sum(s['cls'] == 'close' for s in segs_done)}, "
         f"safe {sum(s['cls'] == 'safe' for s in segs_done)}, unsure {sum(s['cls'] == 'unsure' for s in segs_done)}, "
         f"near_unspecified (never scored) {sum(s['cls'] is None for s in segs_done)}).", ""]

    # sanity: offline dwell counter reproduces the logged alarm exactly
    mism = 0
    for r in done:
        head, fr = data[base][r]
        p = head["params"]
        rec_flags = recompute(fr, zones[r], "foot", p["dwell_frames"])
        mism += sum(int(a) != f["alarm"] for a, f in zip(rec_flags, fr))
    L += [f"Check: re-computing Gael's dwell counter offline reproduces the logged per-frame ALARM status "
          f"({'exactly' if mism == 0 else f'{mism} frames differ'}).", ""]

    systems = {}
    for tag in args.tags:
        al = {}
        for r in done:
            head, fr = data[tag][r]
            al[r] = runs([f["t"] for f in fr], [f["alarm"] for f in fr])
        p = data[tag][done[0]][0]["params"]
        systems[f"Gael [{tag}] as shipped: area {p['min_area']}-{p['max_area']} px, dwell {p['dwell_frames']} frames"] = al
    yolo = {pol: {r: v for r, v in yolo_alarms(pol).items() if r in done} for pol in ("on", "merged")}

    for pol, pname in (("on", "On-track policy (ALARM only for vehicles on the tracks)"),
                       ("merged", "Merged policy (ALARM for on the tracks OR too close)")):
        L += [f"## {pname}", "", "### Clip level (each labelled clip: alarmed or not)", "",
              "| System | Unsure clips | n | F1 | Recall | Precision | FA rate |", "|---|---|---|---|---|---|---|"]
        rows = list(systems.items()) + [("YOLO geometry (E8 rule, YOLO only)", yolo[pol])]
        for name, al in rows:
            for u, uname in (("excluded", "excluded"), ("as_alarm", "counted as alarm"), ("as_no_alarm", "counted as no alarm")):
                m = clip_metrics(al, segs_done, pol, u)
                L.append(f"| {name} | {uname} | {m['n']} | {fmt(m)} |")
        L += ["", "### Continuous (all alarms over the recordings; unsure excluded)", "",
              "| System | Alarms/h | False/h | Unlabelled/h | Precision | Recall |", "|---|---|---|---|---|---|"]
        for name, al in rows:
            c = continuous(al, segs_done, pol, "excluded", hrs); m = clip_metrics(al, segs_done, pol, "excluded")
            L.append(f"| {name} | {c['alarms_h']:.1f} | {c['false_h']:.1f} | {c['unl_h']:.1f} | {c['precision']:.2f} | {m['recall']:.2f} |")
        L.append("")

    # ---------- offline tuning of the decision stage (same tracks)
    L += ["## Offline variants of the decision stage (same SuBSENSE masks and tracks)", "",
          "Gael's dwell counter re-run on the logged tracks with another 'in the zone' rule and dwell time. "
          "Clip level, unsure excluded.", "",
          "| Rule | Dwell | On-track F1 / recall / FA | Merged F1 / recall / FA | Alarms/h | False/h (merged) |", "|---|---|---|---|---|---|"]
    variants = {}
    for rule, rname in (("foot", "Gael: bottom-centre point inside zone"), ("footprint", "footprint overlaps zone >= 5%"),
                        ("near", "footprint on / within 0.75 box-heights")):
        for secs in (1.0, 2.0, 3.0, 5.0):
            al = {}
            for r in done:
                head, fr = data[base][r]
                n = 30 if (secs == 1.0 and rule == "foot") else int(round(secs * head["fps"]))
                al[r] = runs([f["t"] for f in fr], recompute(fr, zones[r], rule, n))
            variants[(rule, secs)] = al
            mo, mm = clip_metrics(al, segs_done, "on", "excluded"), clip_metrics(al, segs_done, "merged", "excluded")
            c = continuous(al, segs_done, "merged", "excluded", hrs)
            d = "30 frames (default)" if (secs == 1.0 and rule == "foot") else f"{secs:.0f} s"
            L.append(f"| {rname} | {d} | {mo['F1']:.2f} / {mo['recall']:.2f} / {mo['FA']:.2f} | "
                     f"{mm['F1']:.2f} / {mm['recall']:.2f} / {mm['FA']:.2f} | {c['alarms_h']:.1f} | {c['false_h']:.1f} |")
    L.append("")

    # ---------- where alarm-worthy clips are lost (default run)
    head0 = data[base][done[0]][0]["params"]
    diag = []
    for s in segs_done:
        if truth(s, "merged", "excluded") is not True:
            continue
        head, fr = data[base][s["recording"]]
        hit = any(overlaps(a, b, s["start"], s["end"], TOL) for a, b in systems[next(iter(systems))].get(s["recording"], []))
        d = diagnose(s, fr, head["fps"], head["zone"], head0["min_area"], head0["max_area"])
        if d:
            diag.append({**s, **d, "hit": hit, "dur": s["end"] - s["start"]})
    miss = [d for d in diag if not d["hit"]]
    L += ["## Where Gael's pipeline loses the alarm-worthy clips (default run)", "",
          f"Alarm-worthy clips (on track or too close): {len(diag)}; caught {len(diag) - len(miss)}, missed {len(miss)}. "
          "Each missed clip is assigned to the first stage that fails on most of its event frames.", "",
          "| Stage that fails | On-track missed | Too-close missed |", "|---|---|---|"]
    st = Counter((d["stage"], d["cls"]) for d in miss)
    for stage in sorted({d["stage"] for d in miss}):
        L.append(f"| {stage} | {st[(stage, 'on')]} | {st[(stage, 'close')]} |")
    ontrack = [d for d in diag if d["cls"] == "on"]
    L += ["", "Average share of event frames (on-track clips):", "",
          "| Clips | n | foreground blob in zone | blob within area limits | blob too big | blob too small | confirmed track foot in zone | mean max dwell (s) |",
          "|---|---|---|---|---|---|---|---|"]
    for name, g in (("caught", [d for d in ontrack if d["hit"]]), ("missed", [d for d in ontrack if not d["hit"]])):
        if g:
            L.append(f"| {name} | {len(g)} | " + " | ".join(f"{np.mean([d[k] for d in g]):.2f}" for k in
                     ("fg", "pass", "too_big", "too_small", "track_in")) + f" | {np.mean([d['max_dwell_s'] for d in g]):.1f} |")
    L += ["", "By site / lighting (merged policy, default run, clip recall):", "", "| Subset | n | recall |", "|---|---|---|"]
    for name, f in (("10th", lambda d: d["site"] == "10th"), ("bicentennial", lambda d: d["site"] == "bicentennial"),
                    ("day", lambda d: d["lighting"] == "day"), ("dusk", lambda d: d["lighting"] == "dusk"),
                    ("night", lambda d: d["lighting"] == "night"), ("stop lasts > 20 s", lambda d: d["dur"] > 20),
                    ("stop lasts <= 20 s", lambda d: d["dur"] <= 20)):
        g = [d for d in diag if f(d)]
        if g:
            L.append(f"| {name} | {len(g)} | {np.mean([d['hit'] for d in g]):.2f} |")
    L.append("")

    # ---------- absorption on real stops: share of on-track stops still foreground t seconds after the stop starts
    curve = defaultdict(list)
    for d in ontrack:
        if d["start"] < 10 or d["dur"] < 20:
            continue
        head, fr = data[base][d["recording"]]
        import cv2
        poly = np.asarray(head["zone"], np.int32)
        for f in fr:
            dt = f["t"] - d["start"]
            if 0 <= dt <= min(d["dur"], 60):
                inz = any(cv2.pointPolygonTest(poly, (bl[0] + bl[2] / 2, bl[1] + bl[3]), False) >= 0
                          or cv2.pointPolygonTest(poly, (bl[0] + bl[2] / 2, bl[1] + bl[3] / 2), False) >= 0 for bl in f["blobs"])
                curve[int(dt)].append(inz)
    if curve:
        L += ["Absorption on real stops (on-track stops that start >= 10 s into the recording and last >= 20 s): share of "
              "frames with a foreground blob in the zone, by seconds since the stop began:", "",
              "| s after stop | " + " | ".join(str(k) for k in (0, 2, 5, 10, 15, 20, 30, 45, 60) if k in curve) + " |",
              "|---|" + "---|" * sum(k in curve for k in (0, 2, 5, 10, 15, 20, 30, 45, 60)),
              "| foreground | " + " | ".join(f"{np.mean(curve[k]):.2f}" for k in (0, 2, 5, 10, 15, 20, 30, 45, 60) if k in curve) + " |", ""]
    json.dump({"diag": diag, "curve": {k: float(np.mean(v)) for k, v in curve.items()}},
              open(HERE / tagged("gael_diag.json"), "w"), indent=1, default=str)
    text = "\n".join(L)
    print(text)
    (HERE / tagged("gael_results.md")).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
