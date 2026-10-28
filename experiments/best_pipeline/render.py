"""Render the best pipeline's output on every recording, for checking false alarms and misses by eye.

Input: the E41 runs (data/best_pipeline/runs/<rec>/: detections, alarms with levels, CHECK queue with the VLM text,
Track 2 alerts), the original videos, the hand-drawn zones, and the v4 labels + Track 2 truth for comparison.
Output per recording: data/best_pipeline/render/<rec>.mp4 (960x540, half the frame rate, H.264) showing
  zones          rail zone (red), too-close areas (orange)
  boxes          every YOLO11m box (thin grey); the vehicle of a running stop in colour with its stopped time
  top bar        video time; Track 1 status (ALARM HIGH / NORMAL, on the tracks / too close, '(on the rails 5 s+, moving)'
                 for the dwell rule of pipeline v2, or 'stopped x s' before
                 the alarm); Track 2 status (occupied / ALERT); a CHECK banner with the VLM category + description
  bottom bar     the labelled clip(s) at this moment, and the verdict of what is on screen:
                 alarm on an alarm-worthy clip = CORRECT, alarm on safe clips only = FALSE ALARM, alarm on no clip =
                 UNLABELLED, alarm-worthy clip without any alarm = MISSED (and whether the CHECK queue caught it)
  timeline       the whole recording: labels (top row), alarms, CHECK items, Track 2 alerts, and a cursor
Also data/best_pipeline/render/index.html: every alarm, CHECK item and missed event with its verdict; a click plays the
video from that moment (open the page locally; it is not published).

    .venv-vjepa/bin/python experiments/best_pipeline/render.py [--jobs 4] [REC ...]
"""

from __future__ import annotations

import csv
import html
import json
import sys
import textwrap
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
B = ROOT / "data" / "best_pipeline"; RUNS = B / "runs"; OUT = B / "render"
DS = ROOT / "data" / "railway_crossing_stops_v4"
W, H, TOP, BOT = 960, 540, 64, 92
ON = {"on_track_full", "on_track_partial", "on_track_slow_long"}
CLOSE = {"near_foul_zone", "near_exit_side"}
SAFE = {"near_behind_stop_line", "moving_normal", "moving_slow_or_brief_stop", "moving_cross_road"}
RED, ORANGE, GREEN, BLUE, PURPLE, GREY, WHITE = (40, 40, 220), (0, 150, 255), (90, 170, 60), (200, 120, 40), (160, 70, 150), (150, 150, 150), (255, 255, 255)
TOL = 1.0
NAMES = {"on_track_full": "ON THE TRACKS (full)", "on_track_partial": "ON THE TRACKS (partly)", "on_track_slow_long": "ON THE TRACKS (slow)",
         "near_foul_zone": "TOO CLOSE", "near_exit_side": "TOO CLOSE (exit side)", "near_behind_stop_line": "waiting behind stop line",
         "moving_normal": "moving", "moving_slow_or_brief_stop": "slow / brief stop", "moving_cross_road": "crossing road"}


def clock(t):
    cs = int(round(t * 100)); m, cs = divmod(cs, 6000)
    return f"{m:02d}:{cs / 100:05.2f}"


def cls_of(sub):
    return "on" if sub in ON else "close" if sub in CLOSE else "safe" if sub in SAFE else None


def overlaps(a0, a1, b0, b1, tol=TOL):
    return a0 <= b1 + tol and b0 <= a1 + tol


def video_path(rec):
    site, name = rec.split("_", 1)
    return ROOT / "data" / "railwayvids" / site / "unclipped" / f"{name}.MP4"


def events(rec):
    """alarms / CHECK items / missed clips with their verdicts"""
    segs = [s for s in csv.DictReader(open(DS / "annotations" / "segments.csv")) if s["recording"] == rec]
    for s in segs:
        s["cls"] = cls_of(s["sublabel"]); s["a"] = float(s["event_start_s"]); s["b"] = float(s["event_end_s"])
    al = json.loads((RUNS / rec / "alarms.json").read_text()); q = json.loads((RUNS / rec / "check_queue.json").read_text())
    for x in al:
        hit = {s["cls"] for s in segs if overlaps(x["alarm_at"], x["end"], s["a"], s["b"])} - {None}
        x["verdict"] = "CORRECT" if hit & {"on", "close"} else "FALSE ALARM" if hit else "UNLABELLED"
    for x in q:
        hit = {s["cls"] for s in segs if overlaps(x["start"], x["end"], s["a"], s["b"])} - {None}
        x["verdict"] = "REAL EVENT" if hit & {"on", "close"} else "not real" if hit else "unlabelled"
    missed = []
    for s in segs:
        if s["cls"] in ("on", "close") and not any(overlaps(x["alarm_at"], x["end"], s["a"], s["b"]) for x in al):
            s["in_check"] = any(overlaps(x["start"], x["end"], s["a"], s["b"]) for x in q); missed.append(s)
    return segs, al, q, missed


def zone_overlay(rec, size):
    z = json.loads((ROOT / "data" / "zones_v2" / f"{rec}.json").read_text())
    sx, sy = W / size[0], H / size[1]
    sc = lambda p: np.round(np.float32(p) * [sx, sy]).astype(np.int32)
    return sc(z["rail"]), [sc(p) for p in z["approach"]], (sx, sy)


def put(img, txt, xy, scale=0.5, color=WHITE, thick=1, bg=None):
    (w, h), base = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = xy
    if bg is not None:
        cv2.rectangle(img, (x - 3, y - h - 4), (x + w + 3, y + base + 1), bg, -1)
    cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)
    return w


def timeline(dur, segs, al, q, t2, width):
    """static strip: labels / alarms / CHECK / Track 2 rows"""
    tl = np.full((40, width, 3), 30, np.uint8)
    X = lambda t: int(np.clip(t / dur * (width - 1), 0, width - 1))
    for s in segs:
        c = RED if s["cls"] == "on" else ORANGE if s["cls"] == "close" else GREEN if s["cls"] == "safe" else GREY
        cv2.rectangle(tl, (X(s["a"]), 2), (max(X(s["a"]) + 1, X(s["b"])), 10), c, -1)
    for x in al:
        c = {"CORRECT": GREEN, "FALSE ALARM": RED, "UNLABELLED": GREY}[x["verdict"]]
        cv2.rectangle(tl, (X(x["alarm_at"]), 13), (max(X(x["alarm_at"]) + 1, X(x["end"])), 21), c, -1)
    for x in q:
        cv2.rectangle(tl, (X(x["start"]), 24), (max(X(x["start"]) + 1, X(x["end"])), 29), PURPLE, -1)
    for a, b in t2:
        cv2.rectangle(tl, (X(a), 32), (max(X(a) + 1, X(b)), 37), BLUE, -1)
    return tl


def render(rec):
    tic = time.time(); OUT.mkdir(parents=True, exist_ok=True)
    segs, al, q, missed = events(rec)
    det = json.loads((RUNS / rec / "detections.json").read_text()); fr = det["frames"]; ft = np.array([f["t"] for f in fr])
    t2 = json.loads((RUNS / rec / "track2.json").read_text()); occ_t = np.array(t2["t"]); occ = np.array(t2["occupied"], bool); alerts = t2["alerts"]
    stops = json.loads((RUNS / rec / "track1.json").read_text())
    rail, appr, (sx, sy) = zone_overlay(rec, det["size"])
    cap = cv2.VideoCapture(str(video_path(rec))); fps = cap.get(cv2.CAP_PROP_FPS) or 25.0; n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur = n / fps; step = 2; ofps = fps / step
    tl = timeline(dur, segs, al, q, alerts, W - 20)
    import subprocess
    import imageio_ffmpeg
    ff = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                           "-s", f"{W}x{H + TOP + BOT}", "-r", f"{ofps:.4f}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                           "-crf", "31", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(OUT / f"{rec}.mp4")], stdin=subprocess.PIPE)
    i = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % step:
            i += 1; continue
        ok, f = cap.retrieve(); i += 1
        if not ok:
            continue
        t = (i - 1) / fps
        img = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)
        k = int(np.argmin(np.abs(ft - t)))
        a_on = [x for x in al if x["alarm_at"] <= t <= x["end"]]
        pre = [s for s in stops if s["start"] <= t < s["alarm_at"]]
        # zones (filled lightly while a Track 1 alarm is on)
        ov = img.copy()
        if a_on:
            cv2.fillPoly(ov, [rail], RED); [cv2.fillPoly(ov, [p], ORANGE) for p in appr]
            img = cv2.addWeighted(ov, 0.18, img, 0.82, 0)
        cv2.polylines(img, [rail], True, RED, 2, cv2.LINE_AA); [cv2.polylines(img, [p], True, ORANGE, 2, cv2.LINE_AA) for p in appr]
        for x1, y1, x2, y2, cl, cf in fr[k]["boxes"]:
            cv2.rectangle(img, (int(x1 * sx), int(y1 * sy)), (int(x2 * sx), int(y2 * sy)), GREY, 1)
        for s in pre + a_on:
            x1, y1, x2, y2 = s["box"]; col = RED if s["kind"] == "on" else ORANGE
            cv2.rectangle(img, (int(x1 * sx), int(y1 * sy)), (int(x2 * sx), int(y2 * sy)), col, 3)
            put(img, f"{'ON TRACKS' if s['kind'] == 'on' else 'TOO CLOSE'} {t - s['start']:.1f}s", (int(x1 * sx), max(14, int(y1 * sy) - 6)), 0.5, WHITE, 1, col)
        # top bar
        top = np.full((TOP, W, 3), 25, np.uint8)
        put(top, f"{rec}   t = {clock(t)}", (10, 22), 0.6, WHITE, 1)
        if a_on:
            x = max(a_on, key=lambda e: e["level"] == "HIGH")
            msg = f"TRACK 1 ALARM {x['level']}: {'ON THE TRACKS' if any(e['kind'] == 'on' for e in a_on) else 'TOO CLOSE'}"
            if all(e.get("rule") == "dwell" for e in a_on):
                msg += " (on the rails 5 s+, moving)"
            put(top, msg, (10, 52), 0.65, WHITE, 2, RED if x["level"] == "HIGH" else ORANGE)
        elif pre:
            put(top, f"Track 1: vehicle stopped {t - pre[0]['start']:.1f} s (alarm at 3 s)", (10, 52), 0.55, (0, 220, 255), 1)
        else:
            put(top, "Track 1: no alarm", (10, 52), 0.55, GREEN, 1)
        j = int(np.argmin(np.abs(occ_t - t)))
        if any(a <= t <= b for a, b in alerts):
            put(top, "TRACK 2 ALERT: crossing occupied", (560, 52), 0.55, WHITE, 2, BLUE)
        else:
            put(top, "Track 2: " + ("something in the area" if occ[j] else "clear"), (560, 52), 0.5, (230, 200, 160) if occ[j] else GREEN, 1)
        cq = [x for x in q if x["start"] <= t <= x["end"]]
        if cq:
            v = cq[0].get("vlm", {}); fl = cq[0].get("flow") or {}
            put(img, f"CHECK (V-JEPA, no alarm)  VLM: {v.get('category', '?')}  still {fl.get('longest_still_s', '?')} s  [{cq[0]['verdict']}]", (8, 18), 0.48, WHITE, 1, PURPLE)
            for li, line in enumerate(textwrap.wrap(v.get("description", ""), 120)[:2]):
                put(img, line, (8, 40 + 18 * li), 0.4, WHITE, 1, PURPLE)
        # bottom bar: labels + verdicts + timeline
        bot = np.full((BOT, W, 3), 25, np.uint8)
        lab = [s for s in segs if s["a"] <= t <= s["b"]]
        txt = "LABEL: " + (", ".join(sorted({NAMES.get(s["sublabel"], s["sublabel"]) for s in lab})) if lab else "none")
        lc = RED if any(s["cls"] == "on" for s in lab) else ORANGE if any(s["cls"] == "close" for s in lab) else GREEN if lab else GREY
        put(bot, txt, (10, 20), 0.5, lc, 1)
        verd = [x["verdict"] for x in al if x["alarm_at"] - TOL <= t <= x["end"] + TOL]
        ms = [s for s in missed if s["a"] <= t <= s["b"]]
        xpos = 520
        for v_ in sorted(set(verd)):
            xpos += put(bot, v_, (xpos, 20), 0.5, WHITE, 2, {"CORRECT": GREEN, "FALSE ALARM": RED, "UNLABELLED": GREY}[v_]) + 14
        for s in ms[:1]:
            put(bot, "MISSED (labelled, no alarm)" + ("; in CHECK queue" if s["in_check"] else ""), (xpos, 20), 0.5, WHITE, 2, (0, 0, 160))
        bot[34:74, 10:W - 10] = tl
        cx = 10 + int(t / dur * (W - 21)); cv2.line(bot, (cx, 30), (cx, 78), WHITE, 2)
        put(bot, "labels | alarms (green correct, red false, grey unlabelled) | CHECK | Track 2", (10, 88), 0.36, GREY, 1)
        ff.stdin.write(np.vstack([top, img, bot]).tobytes())
    ff.stdin.close(); ff.wait()
    return rec, al, q, missed, round(time.time() - tic)


def index(results):
    rows = []
    for rec, al, q, missed, _ in sorted(results):
        ev = [("ALARM " + x["level"], x["alarm_at"], x["end"], x["verdict"], x["kind"] + (" (dwell)" if x.get("rule") == "dwell" else "")) for x in al]
        ev += [("CHECK", x["start"], x["end"], x["verdict"], (x.get("vlm") or {}).get("category", "")) for x in q]
        ev += [("MISSED", s["a"], s["b"], "in CHECK queue" if s["in_check"] else "not caught", s["sublabel"]) for s in missed]
        for kind, a, b, v, extra in sorted(ev, key=lambda e: e[1]):
            rows.append(f"<tr class='{html.escape(v.replace(' ', '_'))}'><td>{rec}</td><td>{kind}</td><td>{html.escape(extra)}</td>"
                        f"<td>{v}</td><td><a href='#' onclick=\"play('{rec}',{max(0, a - 3):.1f});return false\">{clock(a)[:-1]}</a></td>"
                        f"<td>{b - a:.0f} s</td></tr>")
    summ = {}
    for rec, al, q, missed, _ in results:
        for x in al:
            summ[x["verdict"]] = summ.get(x["verdict"], 0) + 1
        summ["MISSED"] = summ.get("MISSED", 0) + len(missed)
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>Pipeline review</title><style>
body{{font-family:-apple-system,Segoe UI,Arial,sans-serif;margin:16px;background:#f6f7f9;color:#1b2430}}
#wrap{{display:flex;gap:16px;align-items:flex-start}} video{{width:960px;max-width:60vw;background:#000}}
table{{border-collapse:collapse;font-size:13px}} td,th{{padding:3px 8px;border-bottom:1px solid #ddd}} #list{{max-height:90vh;overflow:auto}}
.FALSE_ALARM td{{background:#f8e1de}} .not_caught td{{background:#fbe9c8}} .CORRECT td{{background:#e3f2ea}} .REAL_EVENT td{{background:#ece3f5}}
select{{margin-bottom:8px}}</style></head><body>
<h2>Best pipeline on all recordings: alarms, CHECK items and missed events</h2>
<p>Totals: {", ".join(f"{k} {v}" for k, v in sorted(summ.items()))}. Click a time to play that moment (starts 3 s before).
Filter: <select id="f" onchange="filt()"><option value="">all</option><option>FALSE_ALARM</option><option>not_caught</option>
<option>in_CHECK_queue</option><option>UNLABELLED</option><option>CORRECT</option></select></p>
<div id="wrap"><div><video id="v" controls></video><div id="now"></div></div>
<div id="list"><table><tr><th>Recording</th><th>What</th><th>Kind / VLM</th><th>Verdict</th><th>Time</th><th>Length</th></tr>
{''.join(rows)}</table></div></div>
<script>
function play(r,t){{const v=document.getElementById('v');const src=r+'.mp4';
 if(!v.src.endsWith(src)){{v.src=src;v.onloadedmetadata=()=>{{v.currentTime=t;v.play();}};}} else {{v.currentTime=t;v.play();}}
 document.getElementById('now').textContent=r+' from '+t.toFixed(1)+' s';}}
function filt(){{const f=document.getElementById('f').value;document.querySelectorAll('#list tr').forEach((tr,i)=>{{if(i==0)return;
 tr.style.display=(!f||tr.className===f)?'':'none';}});}}
</script></body></html>"""
    (OUT / "index.html").write_text(page)


def main() -> int:
    args = sys.argv[1:]; jobs = 4
    if "--jobs" in args:
        jobs = int(args[args.index("--jobs") + 1]); args = [a for a in args if a not in ("--jobs", str(jobs))]
    recs = args or sorted(p.name for p in RUNS.iterdir() if (p / "alarms.json").exists())
    with ProcessPoolExecutor(jobs) as ex:
        res = []
        for r in ex.map(render, recs):
            res.append(r); print(r[0], f"{r[4]} s", flush=True)
    if not args or len(recs) > 1:
        index(res)
    print("videos and index.html in", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
