"""V-JEPA 2 patch features for the railwayvids clips and per-recording references.

Per window (16 frames, every 4th frame, ~2.1 s; one window per second) we keep the
encoder's patch tokens averaged over time: a 16x16x1024 grid. Per recording, 40
windows spread over the whole video give a per-patch *median* reference (the
feature-space analogue of a median background).

    .venv-vjepa/bin/python experiments/railwayvids/vjepa_extract.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import AutoModel

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "railwayvids"
WORK = ROOT / "data" / "railwayvids_work"
CACHE = WORK / "vjepa"
MODEL = "facebook/vjepa2-vitl-fpc64-256"
FRAMES, STEP, SIZE, GRID = 16, 4, 256, 16
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
DUPLICATES = {f"bicentennial/normal/clip{k}.mp4" for k in (7, 8, 9, 10)}   # byte-identical to 10th/normal


def clip_table() -> list[dict]:
    src = json.loads((ROOT / "experiments" / "railwayvids" / "clip_sources.json").read_text())
    rows = []
    for r in src:
        if r["clip"] in DUPLICATES:
            continue
        site, kind, name = r["clip"].split("/")
        rec = r["source"].replace("/unclipped/", "_")[:-4]
        rows.append({"clip": r["clip"], "site": site, "label": int(kind == "ontracks"), "recording": rec,
                     "start_in_source": r["start_in_source"], "id": f"{site}_{kind}_{name[:-4]}"})
    return rows


def windows_tokens(model, dev, frames: list[np.ndarray]) -> np.ndarray:
    x = np.stack([cv2.cvtColor(cv2.resize(f, (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                  for f in frames]).astype(np.float32) / 255
    x = torch.from_numpy(((x - MEAN) / STD).transpose(0, 3, 1, 2))[None].to(dev, torch.float16)
    with torch.no_grad():
        tok = model(pixel_values_videos=x, skip_predictor=True).last_hidden_state[0]
    return tok.float().cpu().numpy().reshape(FRAMES // 2, GRID, GRID, -1).mean(axis=0).astype(np.float16)


def read_span(cap, start_frame: int) -> list[np.ndarray] | None:
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    out = []
    for i in range(FRAMES * STEP):
        ok, f = cap.read()
        if not ok:
            return None
        if i % STEP == 0:
            out.append(f)
    return out


def main() -> int:
    CACHE.mkdir(parents=True, exist_ok=True)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModel.from_pretrained(MODEL, attn_implementation="sdpa").eval().to(dev, torch.float16)
    clips = clip_table()
    (CACHE / "clips.json").write_text(json.dumps(clips, indent=1))

    for rec in sorted({c["recording"] for c in clips} | {p.stem for p in (WORK / "refs").glob("*.png")}):
        out = CACHE / f"ref_{rec}.npy"
        if out.exists():
            continue
        site, name = rec.split("_", 1)
        cap = cv2.VideoCapture(str(DATA / site / "unclipped" / f"{name}.MP4"))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        toks = [windows_tokens(model, dev, fr) for s in np.linspace(0, n - FRAMES * STEP - 2, 40).astype(int)
                if (fr := read_span(cap, int(s))) is not None]
        np.save(out, np.median(np.stack(toks).astype(np.float32), axis=0).astype(np.float16))
        print(f"reference {rec}: {len(toks)} windows", flush=True)

    for c in clips:
        out = CACHE / f"clip_{c['id']}.npy"
        if out.exists():
            continue
        cap = cv2.VideoCapture(str(DATA / c["clip"]))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        toks, times = [], []
        for s in range(0, n - FRAMES * STEP + 1, int(round(fps))):
            fr = read_span(cap, s)
            if fr is None:
                break
            toks.append(windows_tokens(model, dev, fr))
            times.append((s + FRAMES * STEP / 2) / fps)
        np.save(out, np.stack(toks))
        np.save(CACHE / f"clip_{c['id']}_t.npy", np.array(times))
        print(f"clip {c['id']}: {len(toks)} windows", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
