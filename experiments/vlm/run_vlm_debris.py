"""E23: can the VLM see debris on the tracks, name it, and describe weather / time of day?

Frames: 5 with debris (storm recording 10th_DSCF0348: cardboard blown over the rails, pieces and knocked-over cones,
small debris in heavy rain) and 6 controls without debris (storm, clear day, busy day, dusk, night x2).
Seven ways of asking (Qwen3-VL-8B 4-bit, local, greedy, free text):
  S1 generic      one frame: "Describe this image in detail."
  S2 structured   one frame: weather, time of day, road surface, objects on/near the tracks, anything that should not be there
  S3 multi        6 frames over ~5 s (times given) + the S2 questions + what moves
  S4 zone         one frame with the rail zone outlined red: any non-vehicle object inside the red area? what is it?
  S5 crop         full-resolution crop around the rail zone + the S4 question
  S6 boxes        a simple change detector (difference to the empty-crossing median) proposes up to 5 changed spots in the
                  zones, drawn as lettered boxes: what is in each box, is it debris?
  S7 pair         the empty-crossing picture + the current frame, both with the rail zone outlined: what is different?

    .venv-vlm/bin/python experiments/vlm/run_vlm_debris.py
Writes data/vlm_runs/<model>/debris.jsonl, frames under frames/debris/, and experiments/vlm/debris_results.md
"""

from __future__ import annotations

import json
import string
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RAW = ROOT / "data" / "railwayvids"
REFS = ROOT / "data" / "railwayvids_work" / "refs"
Z2 = ROOT / "data" / "zones_v2"
RUN = ROOT / "data" / "vlm_runs" / "Qwen3-VL-8B-Instruct-4bit"
OUT = RUN / "frames" / "debris"

SAMPLES = [  # (id, recording, t, has_debris, truth note)
    ("D1", "10th_DSCF0348", 15.5, True, "storm, dusk; a large cardboard piece blown across/over the rails"),
    ("D2", "10th_DSCF0348", 16.5, True, "storm, dusk; cardboard pieces on/next to the rails, knocked-over traffic cone"),
    ("D3", "10th_DSCF0348", 17.5, True, "storm, dusk; debris pieces near the rails, knocked-over cone"),
    ("D4", "10th_DSCF0348", 31.0, True, "storm, dusk; small debris (cardboard, palm pieces) on the road and rails, cones knocked over"),
    ("D5", "10th_DSCF0348", 53.0, True, "storm, heavy rain, dusk; small debris on the road near the tracks"),
    ("C1", "10th_DSCF0348", 384.0, False, "storm, dusk; normal traffic, no debris reported"),
    ("C2", "10th_DSCF0311", 330.0, False, "clear day; no debris"),
    ("C3", "bicentennial_DSCF0022", 140.0, False, "clear day, busy intersection; no debris"),
    ("C4", "10th_DSCF0344", 470.0, False, "dusk; no debris"),
    ("C5", "10th_DSCF0302", 420.0, False, "night (infrared); no debris"),
    ("C6", "bicentennial_DSCF0064", 470.0, False, "night (infrared); no debris"),
]

Q_STRUCT = """This is a frame from a fixed traffic camera at a railway grade crossing, where a road crosses railway tracks.
Answer in plain words:
1. Weather: what is the weather like (clear, cloudy, rain, storm, wind, fog...)? How can you tell?
2. Time of day and lighting: day, dusk/dawn, or night? Is the image in colour or black-and-white (infrared)?
3. Road surface: dry or wet?
4. List every object you can see on or right next to the railway tracks (vehicles, people, cones, boxes, branches, debris...).
5. Is there anything on the tracks that should not be there? If yes, what is it, where exactly is it, and how dangerous is it for a train?"""

Q_MULTI = """These are {n} frames from a fixed traffic camera at a railway grade crossing, in time order (frame times: {times}).
Answer in plain words:
1. Weather: what is the weather like (clear, cloudy, rain, storm, wind, fog...)? How can you tell?
2. Time of day and lighting: day, dusk/dawn, or night? Colour or black-and-white (infrared)?
3. Road surface: dry or wet?
4. List every object you can see on or right next to the railway tracks, and say which ones move between the frames (for example blown by the wind).
5. Is there anything on the tracks that should not be there? If yes, what is it, where is it, and how dangerous is it for a train?"""

Q_ZONE = """This is a frame from a fixed traffic camera at a railway grade crossing. The railway track area is outlined in RED.
Look carefully inside the red area. Is there any object on the tracks that is NOT a vehicle (for example debris, a box, cardboard, branches, a traffic cone, a fallen object)?
If yes: describe each object, what you think it is, and where it is inside the red area. If no: say so. Then say how dangerous the situation is for a train (0-10)."""

Q_CROP = """This is a close-up of the railway tracks at a grade crossing, taken from a fixed traffic camera. The track area is outlined in RED.
Look carefully. Is there any object on the tracks that is NOT a vehicle (for example debris, a box, cardboard, branches, a traffic cone, a fallen object)?
If yes: describe each object, what you think it is, and where it is. If no: say so. Then say how dangerous the situation is for a train (0-10)."""

Q_BOX = """This is a frame from a fixed traffic camera at a railway grade crossing. The railway track area is outlined in RED.
An automatic change detector marked the places that look different from the empty crossing with YELLOW boxes labelled {letters}.
For each lettered box, say what is inside it (for example a vehicle, a person, a traffic cone, cardboard, a branch, debris, a shadow, a reflection, rain, nothing) and whether it is an object on the tracks that could endanger a train."""

Q_PAIR = """You are given two images from the same fixed traffic camera at a railway grade crossing. The railway track area is outlined in RED in both.
Image 1 shows the crossing when it is empty (normal view). Image 2 is the current view.
What is different in image 2 inside or right next to the red area? Name each new object (vehicle, person, cone, box, cardboard, branch, debris...), say where it is, and whether it endangers a train. Also describe the weather and the time of day in image 2."""


def frame(rec, t):
    site, name = rec.split("_", 1)
    cap = cv2.VideoCapture(str(RAW / site / "unclipped" / f"{name}.MP4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * (cap.get(cv2.CAP_PROP_FPS) or 30))))
    ok, f = cap.read()
    return f


def zones(rec):
    z = json.loads((Z2 / f"{rec}.json").read_text())
    rail = np.round(np.float32(z["rail"])).astype(np.int32)
    allm = np.zeros((720, 1280), np.uint8)
    for p in [z["rail"]] + z["approach"]:
        cv2.fillPoly(allm, [np.round(np.float32(p)).astype(np.int32)], 255)
    return rail, allm


def outline(img, rail, scale):
    out = img.copy()
    cv2.polylines(out, [np.round(rail * scale).astype(np.int32)], True, (0, 0, 255), 2, cv2.LINE_AA)
    return out


def proposals(f, rec, allm, k=5):
    ref = cv2.imread(str(REFS / f"{rec}.png"))
    g1 = cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    g0 = cv2.GaussianBlur(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    d = (cv2.absdiff(g1, g0) > 35).astype(np.uint8) * 255
    d = cv2.morphologyEx(d, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    d = cv2.dilate(d, np.ones((7, 7), np.uint8)) & cv2.dilate(allm, np.ones((25, 25), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(d)
    comps = sorted([st[i] for i in range(1, n) if st[i, 4] >= 150], key=lambda s: -s[4])[:k]
    return [(int(x), int(y), int(x + w), int(y + h)) for x, y, w, h, _ in comps]


def main() -> int:
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    OUT.mkdir(parents=True, exist_ok=True)
    model, processor = load("mlx-community/Qwen3-VL-8B-Instruct-4bit")
    res = []
    with open(RUN / "debris.jsonl", "w") as fo:
        for sid, rec, t, has, note in SAMPLES:
            f = frame(rec, t); rail, allm = zones(rec)
            big = cv2.resize(f, (960, 540), interpolation=cv2.INTER_AREA); s = 960 / 1280
            sdir = OUT / sid; sdir.mkdir(exist_ok=True)

            def save(name, img):
                p = sdir / f"{name}.jpg"; cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 92]); return str(p)
            jobs = []
            jobs.append(("S1 generic", [save("frame", big)], "Describe this image in detail."))
            jobs.append(("S2 structured", [str(sdir / "frame.jpg")], Q_STRUCT))
            times = [round(t - 2.5 + k, 1) for k in range(6)]
            paths = [save(f"multi{k}", cv2.resize(frame(rec, tt), (640, 360), interpolation=cv2.INTER_AREA)) for k, tt in enumerate(times)]
            jobs.append(("S3 multi", paths, Q_MULTI.format(n=6, times=", ".join(f"{tt - times[0]:.1f}s" for tt in times))))
            jobs.append(("S4 zone", [save("zone", outline(big, rail, s))], Q_ZONE))
            x1, y1 = rail.min(0); x2, y2 = rail.max(0)
            pad = 40; x1, y1 = max(0, x1 - pad), max(0, y1 - pad); x2, y2 = min(1280, x2 + pad), min(720, y2 + pad)
            crop = outline(f, rail, 1.0)[y1:y2, x1:x2]
            sc = 960 / max(crop.shape[1], crop.shape[0] * 16 / 9)
            jobs.append(("S5 crop", [save("crop", cv2.resize(crop, (int(crop.shape[1] * sc), int(crop.shape[0] * sc)), interpolation=cv2.INTER_CUBIC))], Q_CROP))
            boxes = proposals(f, rec, allm)
            bimg = outline(big, rail, s); letters = string.ascii_uppercase[:len(boxes)]
            for L_, (a, b, c, d) in zip(letters, boxes):
                a, b, c, d = int(a * s), int(b * s), int(c * s), int(d * s)
                cv2.rectangle(bimg, (a, b), (c, d), (0, 255, 255), 2)
                cv2.rectangle(bimg, (a, max(0, b - 18)), (a + 16, max(18, b)), (0, 255, 255), -1)
                cv2.putText(bimg, L_, (a + 3, max(14, b - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            if boxes:
                jobs.append(("S6 boxes", [save("boxes", bimg)], Q_BOX.format(letters=", ".join(letters))))
            ref = cv2.resize(cv2.imread(str(REFS / f"{rec}.png")), (960, 540), interpolation=cv2.INTER_AREA)
            jobs.append(("S7 pair", [save("ref", outline(ref, rail, s)), str(sdir / "zone.jpg")], Q_PAIR))
            for name, imgs, text in jobs:
                formatted = apply_chat_template(processor, model.config, text, num_images=len(imgs))
                tic = time.perf_counter()
                gen = generate(model, processor, formatted, image=imgs, max_tokens=700, temperature=0.0, verbose=False)
                raw = (gen.text if hasattr(gen, "text") else str(gen)).strip()
                r = {"sample": sid, "recording": rec, "t": t, "has_debris": has, "truth": note, "strategy": name,
                     "images": imgs, "n_boxes": len(boxes), "seconds": round(time.perf_counter() - tic, 1), "text": raw}
                fo.write(json.dumps(r) + "\n"); fo.flush(); res.append(r)
                print(f"{sid} {name}: {r['seconds']} s", flush=True)
    L = ["# E23: VLM and debris / weather / time of day (Qwen3-VL-8B, local)", ""]
    for sid, rec, t, has, note in SAMPLES:
        L += [f"## {sid}: {rec} at {t:.1f} s | {'DEBRIS' if has else 'no debris'} | truth: {note}", ""]
        for r in [x for x in res if x["sample"] == sid]:
            L += [f"**{r['strategy']}**" + (f" ({r['n_boxes']} boxes)" if r["strategy"].startswith("S6") else "") + ":", "",
                  "> " + r["text"].replace("\n", "\n> "), ""]
    (HERE / "debris_results.md").write_text("\n".join(L) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
