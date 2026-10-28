"""E42: why does the best pipeline (E41) raise false alarms and miss events? Automatic diagnostics + drawn frames.

Cases: every Track 1 alarm judged FALSE ALARM or UNLABELLED, and every alarm-worthy clip without an alarm (MISSED).
For alarms (the stop cluster is re-built from the pipeline's YOLO11m detections exactly as the pipeline does):
  moved        how far the box centre travels during the stop (box-heights) and the lowest IoU between consecutive boxes:
               a 'stop' made of a stream of different vehicles moves and changes size
  swapped      appearance change between the first and last second of the stop (colour histogram distance of the box)
  inside       how many separate YOLO boxes lie inside the stop's median box in its middle frame (merged vehicles)
  margins      share of the footprint on the rails / in a too-close area against the 5% / 10% thresholds; length of
               the alarm (alarm at 3 s, so 0 s = the stop lasted barely 3 s)
  labels       the clips it overlaps and the nearest alarm-worthy clip (labelling boundary?)
For misses: the stage that failed
  no box       no YOLO box with its footprint in the area during the clip
  no stop      boxes in the area but no stop of >= 3 s overlapping the clip (moving, flickering, or a short stop)
  too late     a qualifying stop exists but its alarm (start + 3 s) comes after the clip ends
  geometry     a >= 3 s stop overlaps the clip but its footprint misses the rail zone and the too-close areas
  + cut off    the box touches the image edge; lighting from recordings.csv
Each case is drawn (frame in the middle of the stop / clip: zones, all boxes, the stop box, its first and last box).

    .venv-vjepa/bin/python experiments/best_pipeline/error_analysis.py
Writes data/best_pipeline/errors/{cases.json, <id>.jpg, sheet_*.jpg} and experiments/best_pipeline/error_analysis.md
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from pipelines.common.geometry import DrawnZones, StationaryClusters, iou  # noqa: E402

sys.path.insert(0, str(HERE))
import render as RD  # noqa: E402

B = ROOT / "data" / "best_pipeline"; RUNS = B / "runs"; OUT = B / "errors"


def frame_at(cap, fps, t):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps))); ok, f = cap.read()
    return f if ok else None


def hist(img, box):
    x1, y1, x2, y2 = [int(v) for v in box[:4]]
    crop = img[max(0, y1):max(y1 + 1, y2), max(0, x1):max(x1 + 1, x2)]
    h = cv2.calcHist([cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)], [0, 1], None, [18, 8], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten()


def clusters_of(det):
    sc = StationaryClusters()
    for f in det["frames"]:
        sc.update(f["t"], f["boxes"])
    return sc.finish()


def draw(img, zones, boxes, stop=None, first=None, last=None, title=""):
    out = img.copy()
    for m, col in ((zones.close, (0, 150, 255)), (zones.rail, (40, 40, 220))):
        cnt, _ = cv2.findContours((m > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnt, -1, col, 2)
    for b in boxes:
        cv2.rectangle(out, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (200, 200, 200), 1)
    for b, col, w in ((first, (255, 255, 0), 2), (last, (255, 0, 255), 2), (stop, (0, 255, 255), 3)):
        if b is not None:
            cv2.rectangle(out, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, w)
    cv2.rectangle(out, (0, 0), (1280, 34), (20, 20, 20), -1)
    cv2.putText(out, title[:120], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    light = {x["recording"]: x["lighting"] for x in csv.DictReader(open(RD.DS / "annotations" / "recordings.csv"))}
    cases = []
    for rec in sorted(p.name for p in RUNS.iterdir() if (p / "alarms.json").exists()):
        segs, al, q, missed = RD.events(rec)
        det = json.loads((RUNS / rec / "detections.json").read_text()); fr = det["frames"]; ft = np.array([f["t"] for f in fr])
        zones = DrawnZones.load(ROOT / "data" / "zones_v2" / f"{rec}.json", tuple(det["size"]))
        cl = clusters_of(det)
        cap = cv2.VideoCapture(str(RD.video_path(rec))); fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        for x in al:
            if x["verdict"] == "CORRECT":
                continue
            c = min(cl, key=lambda c: abs(c.start - x["start"]) + abs(c.last - x["end"]))
            bx = np.stack(c.boxes); h = np.median(bx[:, 3] - bx[:, 1])
            cen = np.c_[(bx[:, 0] + bx[:, 2]) / 2, bx[:, 3]]
            travel = float(np.linalg.norm(cen.max(0) - cen.min(0)) / h)
            cons = [iou(a, b) for a, b in zip(bx[:-1], bx[1:])]
            f0, f1 = frame_at(cap, fps, c.times[0]), frame_at(cap, fps, c.times[-1])
            swap = float(cv2.compareHist(hist(f0, bx[0]), hist(f1, bx[-1]), cv2.HISTCMP_BHATTACHARYYA))
            tm = (c.start + c.last) / 2; k = int(np.argmin(np.abs(ft - tm)))
            mb = x["box"]
            inside = sum(1 for b in fr[k]["boxes"] if b[4] != "person" and mb[0] - 5 <= (b[0] + b[2]) / 2 <= mb[2] + 5
                         and mb[1] - 5 <= (b[1] + b[3]) / 2 <= mb[3] + 5)
            hit = sorted({s["sublabel"] for s in segs if RD.overlaps(x["alarm_at"], x["end"], s["a"], s["b"])})
            near = [s for s in segs if s["cls"] in ("on", "close")]
            gap = min([max(0.0, s["a"] - x["end"], x["alarm_at"] - s["b"]) for s in near], default=None)
            cid = f"{'FA' if x['verdict'] == 'FALSE ALARM' else 'UN'}_{rec}_{int(x['alarm_at'])}"
            case = {"id": cid, "type": x["verdict"], "recording": rec, "lighting": light.get(rec), "t": x["alarm_at"],
                    "end": x["end"], "kind": x["kind"], "level": x["level"], "alarm_len_s": round(x["end"] - x["alarm_at"], 1),
                    "stationary_s": x["stationary_s"], "share_rail": x["share_rail"], "share_close": x["share_close"],
                    "travel_box_heights": round(travel, 2), "min_consecutive_iou": round(min(cons), 2) if cons else None,
                    "appearance_change": round(swap, 2), "boxes_inside": inside, "box_h": round(float(h)),
                    "cut_off": bool(np.median(bx[:, 3]) >= 712 or np.median(bx[:, 0]) <= 3 or np.median(bx[:, 2]) >= 1277),
                    "labels": hit, "gap_to_alarm_worthy_s": None if gap is None else round(gap, 1)}
            img = frame_at(cap, fps, tm)
            cv2.imwrite(str(OUT / f"{cid}.jpg"), cv2.resize(draw(img, zones, [b[:4] for b in fr[k]["boxes"]], mb, bx[0], bx[-1],
                        f"{x['verdict']} {rec} {RD.clock(x['alarm_at'])} {x['kind']} {x['level']} | labels: {', '.join(hit) or 'none'} | "
                        f"moved {travel:.1f} h, swap {swap:.2f}, inside {inside}"), (960, 540)), [cv2.IMWRITE_JPEG_QUALITY, 85])
            cases.append(case)
        for s in missed:
            a, b = s["a"], s["b"]
            ks = [k for k, t in enumerate(ft) if a <= t <= b]
            in_area = [bb for k in ks for bb in fr[k]["boxes"] if bb[4] != "person" and zones.occupied([bb])]
            ov = [c for c in cl if c.start <= b + 1 and c.last >= a - 1 and any(zones.occupied([bb]) for bb in c.boxes)]
            long = [c for c in ov if c.last - c.start >= 3.0]
            if not in_area:
                stage = "no box"
            elif not long:
                stage = "no stop"
            elif all(c.start + 3.0 > b + 1 for c in long):
                stage = "too late"
            else:
                stage = "geometry"
            best = max(ov, key=lambda c: c.last - c.start) if ov else None
            mb = np.median(np.stack(best.boxes), axis=0) if best is not None else None
            kind = DrawnZones.kind(zones, mb) if mb is not None else (None, 0, 0)
            cid = f"MI_{rec}_{int(a)}"
            case = {"id": cid, "type": "MISSED", "recording": rec, "lighting": light.get(rec), "t": a, "end": b,
                    "clip_s": round(b - a, 1), "sublabel": s["sublabel"], "note": s.get("reviewer_note", "")[:160],
                    "stage": stage, "in_check": s["in_check"],
                    "longest_stop_s": round(best.last - best.start, 1) if best is not None else 0.0,
                    "stop_starts_s_into_clip": round(best.start - a, 1) if best is not None else None,
                    "share_rail": round(kind[1], 3), "share_close": round(kind[2], 3),
                    "cut_off": bool(mb is not None and (mb[3] >= 712 or mb[0] <= 3 or mb[2] >= 1277)),
                    "n_box_frames_in_area": len({k for k in ks for bb in fr[k]["boxes"] if zones.occupied([bb])})}
            tm = (a + b) / 2; k = int(np.argmin(np.abs(ft - tm))); img = frame_at(cap, fps, tm)
            cv2.imwrite(str(OUT / f"{cid}.jpg"), cv2.resize(draw(img, zones, [bb[:4] for bb in fr[k]["boxes"]], mb,
                        None if best is None else best.boxes[0], None if best is None else best.boxes[-1],
                        f"MISSED {rec} {RD.clock(a)}-{RD.clock(b)} {s['sublabel']} | {stage} | longest stop {case['longest_stop_s']} s"),
                        (960, 540)), [cv2.IMWRITE_JPEG_QUALITY, 85])
            cases.append(case)
        print(rec, sum(c["recording"] == rec for c in cases), "cases", flush=True)
    (OUT / "cases.json").write_text(json.dumps(cases, indent=1, default=float))
    # sheets of 6 for review
    for typ in ("FALSE ALARM", "UNLABELLED", "MISSED"):
        ids = [c["id"] for c in cases if c["type"] == typ]
        for i in range(0, len(ids), 6):
            ims = [cv2.resize(cv2.imread(str(OUT / f"{x}.jpg")), (640, 360)) for x in ids[i:i + 6]]
            while len(ims) % 2:
                ims.append(np.zeros_like(ims[0]))
            cv2.imwrite(str(OUT / f"sheet_{typ.split()[0].lower()}_{i // 6}.jpg"), np.vstack([np.hstack(ims[j:j + 2]) for j in range(0, len(ims), 2)]))
    print(len(cases), "cases ->", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
