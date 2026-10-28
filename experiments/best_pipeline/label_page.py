"""E42d: labelling page for dataset v5: the moments where the best pipeline (v2, E43) and the v4 labels disagree.

Sections (one card per case, a short video clip each):
  UN  alarms at unlabelled moments (25)       label the vehicle in the yellow box -> new segment
  FA  false alarms (14)                       label the vehicle in the yellow box -> new segment; optionally correct
                                              the overlapping v4 label(s)
  MI  missed alarm-worthy clips (23)          confirm or correct the label; set where the stop really ends (many clips
                                              are 4-5 s snippets around the moment of stopping)
  AR  alarm-worthy clips noted 'On another road' (the note was a default for passing traffic): settle the label
Clips (data/best_pipeline/label_v5/clips/<id>.mp4, 960x540): the hand-drawn zones (rail red, too-close orange), every
YOLO box (thin grey), the alarm's stop box (yellow, while the stop lasts; for misses the longest stop in the area),
and the recording time. The page does not show the pipeline's verdict on the video.

Answers are kept in the browser and saved with 'Download labels' as v5_review_labels.json (also 'Load labels' to
continue elsewhere). Build the dataset from it with experiments/railwayvids/dataset/build_v5.py.

    .venv-vjepa/bin/python experiments/best_pipeline/label_page.py [--jobs 4]
Writes data/best_pipeline/label_v5/{index.html, cases.json, clips/<id>.mp4 + poster .jpg}. Open index.html locally (not published: plates
are visible).
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
from pipelines.common.geometry import DrawnZones, StationaryClusters  # noqa: E402
import render as RD  # noqa: E402

OUT = RD.B / "label_v5"; W, H = 960, 540
TEMPLATE = HERE / "label_page_template.html"
MAX_CLIP = 40.0


def clusters_of(det):
    sc = StationaryClusters()
    for f in det["frames"]:
        sc.update(f["t"], f["boxes"])
    return sc.finish()


def seg_info(s):
    return {"segment_id": s["segment_id"], "sublabel": s["sublabel"], "start": s["a"], "end": s["b"],
            "note": s.get("reviewer_note", ""), "reviewer": s.get("reviewer", "")}


def cases_of(rec):
    segs, al, q, missed = RD.events(rec)
    det = json.loads((RD.RUNS / rec / "detections.json").read_text())
    zones = DrawnZones.load(ROOT / "data" / "zones_v2" / f"{rec}.json", tuple(det["size"]))
    dur = float(next(r for r in csv.DictReader(open(RD.DS / "annotations" / "recordings.csv")) if r["recording"] == rec)["duration_s"])
    out = []
    for x in al:
        if x["verdict"] == "CORRECT":
            continue
        typ = "FA" if x["verdict"] == "FALSE ALARM" else "UN"
        a0, a1 = max(0.0, x["start"] - 3.0), min(dur, min(x["end"], x["start"] + MAX_CLIP - 6) + 3.0)
        over = [seg_info(s) for s in segs if RD.overlaps(x["alarm_at"], x["end"], s["a"], s["b"])]
        out.append({"id": f"{typ}_{rec}_{int(x['alarm_at'])}", "section": typ, "recording": rec, "clip": [round(a0, 1), round(a1, 1)],
                    "event": [round(x["start"], 1), round(x["end"], 1)], "box": [round(v, 1) for v in x["box"]],
                    "box_span": [x["start"], x["end"]], "pipeline": f"{x['kind']} {x['level']}, {'on the rails' if x.get('rule') == 'dwell' else 'stopped'} {x['stationary_s']:.0f} s",
                    "existing": over})
    cl = clusters_of(det); seen = set()
    for s in missed:
        ov = [c for c in cl if c.start <= s["b"] + 1 and c.last >= s["a"] - 1 and any(zones.occupied([b]) for b in c.boxes)]
        best = max(ov, key=lambda c: c.last - c.start) if ov else None
        a0, a1 = max(0.0, s["a"] - 3.0), min(dur, s["a"] - 3.0 + MAX_CLIP, max(s["b"] + 12.0, s["a"] + 20.0))
        out.append({"id": f"MI_{s['segment_id']}", "section": "MI", "recording": rec, "clip": [round(a0, 1), round(a1, 1)],
                    "event": [s["a"], s["b"]], "box": None if best is None else [round(float(v), 1) for v in np.median(np.stack(best.boxes), 0)],
                    "box_span": None if best is None else [best.start, best.last],
                    "pipeline": "no alarm" + (" (in the CHECK queue)" if s["in_check"] else ""), "existing": [seg_info(s)]})
        seen.add(s["segment_id"])
    for s in segs:
        if s["cls"] in ("on", "close") and "another road" in s.get("reviewer_note", "").lower() and s["segment_id"] not in seen:
            hit = any(RD.overlaps(x["alarm_at"], x["end"], s["a"], s["b"]) for x in al)
            a0, a1 = max(0.0, s["a"] - 2.0), min(dur, s["a"] - 2.0 + MAX_CLIP, s["b"] + 4.0)
            out.append({"id": f"AR_{s['segment_id']}", "section": "AR", "recording": rec, "clip": [round(a0, 1), round(a1, 1)],
                        "event": [s["a"], s["b"]], "box": None, "box_span": None,
                        "pipeline": "alarm" if hit else "no alarm", "existing": [seg_info(s)]})
    return out


def cut(rec, cases):
    det = json.loads((RD.RUNS / rec / "detections.json").read_text()); fr = det["frames"]; ft = np.array([f["t"] for f in fr])
    rail, appr, (sx, sy) = RD.zone_overlay(rec, det["size"])
    cap = cv2.VideoCapture(str(RD.video_path(rec))); fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    sc = lambda b: (int(b[0] * sx), int(b[1] * sy), int(b[2] * sx), int(b[3] * sy))
    for c in cases:
        dst = OUT / "clips" / f"{c['id']}.mp4"
        if dst.exists() and dst.with_suffix(".jpg").exists():
            continue
        a0, a1 = c["clip"]
        poster_t = a0 + round(((sum(c["box_span"]) / 2 if c["box"] is not None else sum(c["event"]) / 2) - a0) * fps) / fps
        poster_t = min(max(poster_t, a0), a1 - 1 / fps)
        ff = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                               "-s", f"{W}x{H}", "-r", f"{fps:.4f}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "28",
                               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)], stdin=subprocess.PIPE)
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(a0 * fps)))
        for i in range(int(round((a1 - a0) * fps))):
            ok, img = cap.read()
            if not ok:
                break
            t = a0 + i / fps; img = cv2.resize(img, (W, H))
            cv2.polylines(img, [rail], True, RD.RED, 2, cv2.LINE_AA)
            cv2.polylines(img, appr, True, RD.ORANGE, 2, cv2.LINE_AA)
            k = int(np.argmin(np.abs(ft - t)))
            if abs(ft[k] - t) < 0.3:
                for b in fr[k]["boxes"]:
                    x1, y1, x2, y2 = sc(b)
                    cv2.rectangle(img, (x1, y1), (x2, y2), (190, 190, 190), 1)
            if c["box"] is not None and c["box_span"][0] <= t <= c["box_span"][1]:
                x1, y1, x2, y2 = sc(c["box"])
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 230, 255), 3)
            RD.put(img, f"{c['recording']}  {RD.clock(t)}", (8, 22), 0.6, RD.WHITE, 1, bg=(20, 20, 20))
            if abs(t - poster_t) < 0.5 / fps:
                cv2.imwrite(str(dst.with_suffix(".jpg")), img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            ff.stdin.write(img.tobytes())
        ff.stdin.close(); ff.wait()
    return rec, len(cases)


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=4); args = ap.parse_args()
    (OUT / "clips").mkdir(parents=True, exist_ok=True)
    recs = sorted(p.name for p in RD.RUNS.iterdir() if (p / "alarms.json").exists())
    cases = [c for r in recs for c in cases_of(r)]
    seen = {}
    for c in cases:                                         # e.g. a too-close alarm and a dwell alarm in the same second
        n = seen[c["id"]] = seen.get(c["id"], 0) + 1
        if n > 1:
            c["id"] += "_" + "abcdefgh"[n - 1]
    order = {"UN": 0, "FA": 1, "MI": 2, "AR": 3}
    cases.sort(key=lambda c: (order[c["section"]], c["recording"], c["event"][0]))
    by = {}
    for c in cases:
        by.setdefault(c["recording"], []).append(c)
    with ProcessPoolExecutor(args.jobs) as ex:
        for rec, n in ex.map(cut, by, by.values()):
            print(rec, n, "clips", flush=True)
    (OUT / "cases.json").write_text(json.dumps(cases, indent=1, default=float))
    page = TEMPLATE.read_text().replace("/*CASES*/[]", json.dumps(cases, default=float))
    (OUT / "index.html").write_text(page)
    print({s: sum(c["section"] == s for c in cases) for s in order}, "->", OUT / "index.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
