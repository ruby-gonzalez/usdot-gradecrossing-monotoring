"""Package the annotated segments as a shareable dataset (for Google Drive).

    .venv/bin/python experiments/railwayvids/dataset/derive_labels.py   # first
    .venv/bin/python experiments/railwayvids/dataset/build_dataset.py [--no-zip]

Creates data/railway_crossing_stops_v1/ (and a .zip of it):
  README.md                      data card: sources, label definitions, tags, caveats
  annotations/segments.csv|json  one row per segment
  annotations/recordings.csv     one row per source recording
  clips/<label>/<segment>.mp4    H.264 clips, segment +-2 s padding, no audio
  thumbnails/<segment>.jpg       6-frame strip per segment
  zones/<recording>.json         danger-zone polygon used for the candidates (1280x720 px)
  references/<recording>.png     median background of each recording
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "railwayvids"
WORK = ROOT / "data" / "railwayvids_work"
NAME = "railway_crossing_stops_v2"
OUT = ROOT / "data" / NAME
PAD = 2.0
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
LABEL_DIR = {"stop": "on_track_stop", "near": "near_track_stop", "moving": "moving_or_no_stop", "unsure": "unsure"}
FLAG_SUBLABELS = {"on_track_full", "on_track_partial", "on_track_slow_long", "near_foul_zone", "near_exit_side"}


def rec_file(rec: str) -> Path:
    site, name = rec.split("_", 1)
    return DATA / site / "unclipped" / f"{name}.MP4"


def probe(path: Path) -> tuple[float, float]:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    return fps, cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps


def cut(src: Path, a: float, b: float, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{a:.3f}", "-i", str(src),
                    "-t", f"{b - a:.3f}", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)], check=True)


def strip(video: Path, a: float, b: float, zone: np.ndarray | None, dst: Path, n: int = 6) -> None:
    if dst.exists():
        return
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    tiles = []
    for t in np.linspace(a, b, n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(max(0, t) * fps))
        ok, f = cap.read()
        if not ok:
            continue
        if zone is not None:
            cv2.polylines(f, [np.round(zone).astype(np.int32)], True, (0, 220, 255), 2, cv2.LINE_AA)
        f = cv2.resize(f, (320, 180), interpolation=cv2.INTER_AREA)
        cv2.putText(f, f"{int(t // 60)}:{t % 60:04.1f}", (5, 172), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        tiles.append(f)
    if len(tiles) >= 3:
        rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles) - len(tiles) % 3, 3)]
        cv2.imwrite(str(dst), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])


def lighting(rec: str) -> str:
    img = cv2.imread(str(WORK / "refs" / f"{rec}.png"))
    sat = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1].mean()
    return "night" if sat < 12 else ("dusk" if img.mean() < 90 else "day")


def readme(rows: list[dict]) -> str:
    """DATASET_README.md with the count tables filled in from the rows."""
    from collections import Counter
    src = Counter(r["source"] for r in rows)
    by = Counter((r["label"], r["source"]) for r in rows)
    sub = Counter(r["sublabel"] for r in rows)
    tag = Counter(t for r in rows for t in r["tags"].split(";") if t)
    def n(label, *sources):
        return sum(by[(label, s)] for s in sources)
    rv = ("vjepa_scan_review", "yolo_scan_review")
    label_rows = "\n".join([
        f"| `stop`: a vehicle makes a complete stop **on the tracks** (any part of it over a rail) for > 3 s | `clips/on_track_stop/`, `clips/original_on_track_stop/` | {n('stop', *rv)} | {n('stop', 'original_clip')} |",
        f"| `near`: a vehicle stops **near but not on** the tracks | `clips/near_track_stop/` | {n('near', *rv)} | — |",
        f"| `moving`: moving traffic, no stop (or a stop on the cross road) | `clips/moving_or_no_stop/`, `clips/original_normal/` | {n('moving', *rv)} | {n('moving', 'original_clip')} |",
        f"| `unsure` | `clips/unsure/` | {n('unsure', *rv)} | — |"])
    t = (Path(__file__).parent / "DATASET_README.md").read_text()
    return (t.replace("{{N_SEGMENTS}}", str(len(rows)))
             .replace("{{N_VJEPA}}", str(src["vjepa_scan_review"])).replace("{{N_YOLO}}", str(src["yolo_scan_review"]))
             .replace("{{N_ORIG}}", str(src["original_clip"])).replace("{{LABEL_ROWS}}", label_rows)
             .replace("{{SUBLABELS}}", ", ".join(f"`{k}` {v}" for k, v in sub.most_common()))
             .replace("{{TAGS}}", ", ".join(f"`{k}` {v}" for k, v in tag.most_common())))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-zip", action="store_true")
    args = ap.parse_args()
    ann = json.loads((WORK / "annotations_v2.json").read_text())
    zones = {p.stem: json.loads(p.read_text()) for p in (WORK / "zones").glob("*.json")}
    for sub in ("annotations", "clips", "thumbnails", "zones", "references"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    recs = {}
    for rec in sorted(zones):
        fps, dur = probe(rec_file(rec))
        recs[rec] = {"recording": rec, "site": rec.split("_")[0], "file": f"{rec.split('_')[0]}/unclipped/{rec.split('_', 1)[1]}.MP4",
                     "lighting": lighting(rec), "fps": round(fps, 2), "duration_s": round(dur, 1),
                     "camera_setup": zones[rec]["setup"]}
        shutil.copy(WORK / "zones" / f"{rec}.json", OUT / "zones" / f"{rec}.json")
        shutil.copy(WORK / "refs" / f"{rec}.png", OUT / "references" / f"{rec}.png")

    rows = []
    for i, a in enumerate(sorted(ann, key=lambda x: (x["recording"], x["start"]))):
        rec = a["recording"]
        dur = recs[rec]["duration_s"]
        if a["source"] == "original_clip":
            seg_id = a["id"]
            sub = "original_" + ("on_track_stop" if a["label"] == "stop" else "normal")
            clip_rel = f"clips/{sub}/{seg_id}.mp4"
            (OUT / clip_rel).parent.mkdir(parents=True, exist_ok=True)
            if not (OUT / clip_rel).exists():
                shutil.copy(DATA / a["original_file"], OUT / clip_rel)
            ca, cb = a["start"], a["end"]
            strip(DATA / a["original_file"], 0.3, cb - ca - 0.3, None, OUT / "thumbnails" / f"{seg_id}.jpg")
        else:
            seg_id = f"{a['id']}_{rec}"
            ca, cb = max(0.0, a["start"] - PAD), min(dur, a["end"] + PAD)
            clip_rel = f"clips/{LABEL_DIR[a['label']]}/{seg_id}.mp4"
            cut(rec_file(rec), ca, cb, OUT / clip_rel)
            strip(rec_file(rec), max(0, a["start"]), min(dur, a["end"]),
                  np.asarray(zones[rec]["vertices"], np.float32), OUT / "thumbnails" / f"{seg_id}.jpg")
        tags = sorted(set(a["tags_derived"]) | {recs[rec]["lighting"]})
        rows.append({
            "segment_id": seg_id, "clip_file": clip_rel, "thumbnail": f"thumbnails/{seg_id}.jpg",
            "source": a["source"], "site": a["site"], "recording": rec, "recording_file": recs[rec]["file"],
            "lighting": recs[rec]["lighting"], "event_start_s": round(a["start"], 1), "event_end_s": round(a["end"], 1),
            "clip_start_s": round(ca, 1), "clip_end_s": round(cb, 1),
            "label": a["label"], "sublabel": a["sublabel_derived"],
            "sublabel_source": "original_folder" if a["source"] == "original_clip" else "derived_from_note",
            "found_by": {"original_clip": "hand-picked", "vjepa_scan_review": "V-JEPA scan",
                         "yolo_scan_review": "YOLO scan"}[a["source"]],
            "flag_recommended": a["sublabel_derived"] in FLAG_SUBLABELS or "reviewer_says_flag" in a["tags_derived"],
            "tags": ";".join(tags), "reviewer_note": a.get("note", ""),
            "vjepa_persist_score": a["vjepa_score"],
            "yolo_stationary_s": a.get("yolo_stationary_s"),
        })
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(ann)} segments", flush=True)

    for r in recs.values():
        r["n_segments"] = sum(x["recording"] == r["recording"] for x in rows)
    (OUT / "annotations" / "segments.json").write_text(json.dumps(rows, indent=1))
    with open(OUT / "annotations" / "segments.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    with open(OUT / "annotations" / "recordings.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(next(iter(recs.values()))))
        w.writeheader(); w.writerows(recs.values())
    (OUT / "README.md").write_text(readme(rows))

    if not args.no_zip:
        zpath = ROOT / "data" / f"{NAME}.zip"
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:
            for p in sorted(OUT.rglob("*")):
                if p.is_file():
                    z.write(p, Path(NAME) / p.relative_to(OUT))
        print(f"zip: {zpath} ({zpath.stat().st_size / 1e9:.2f} GB)")
    print(f"dataset: {OUT} ({len(rows)} segments)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
