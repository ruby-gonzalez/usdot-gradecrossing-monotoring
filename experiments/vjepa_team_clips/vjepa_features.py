"""Extract V-JEPA 2 features over the team clips (sliding 2 s windows, every 1 s).

For each window we keep:
  zone   - mean of the encoder's patch tokens that fall inside the danger zone
  glob   - mean of all patch tokens (whole frame)
  base   - a simple non-learned baseline (colour/texture/motion stats of the zone
           plus a tiny grayscale thumbnail), to tell whether V-JEPA adds anything

Frames are resized to 256x256 without cropping (the zones span the full width).

    .venv-vjepa/bin/python experiments/vjepa_team_clips/vjepa_features.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import AutoModel

ROOT = Path(__file__).resolve().parents[2]
CLIPS = ROOT / "data" / "clips"
ZONES = ROOT / "occupancy_monitor" / "zones"
OUT = ROOT / "experiments" / "vjepa_team_clips" / "vjepa_features.npz"

MODEL = "facebook/vjepa2-vitl-fpc64-256"
FRAMES, STEP, HOP_S, SIZE, GRID = 16, 4, 1.0, 256, 16   # 16 frames x every 4th = ~2.1 s at 30 fps
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def load_frames(path: Path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    return frames, fps


def zone_grid(clip: str, w: int, h: int) -> np.ndarray:
    poly = np.asarray(json.loads((ZONES / f"{clip}.json").read_text())["vertices"], np.float32)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 255)
    small = cv2.resize(mask, (SIZE, SIZE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    frac = small.reshape(GRID, SIZE // GRID, GRID, SIZE // GRID).mean(axis=(1, 3))
    sel = frac >= 0.15
    if not sel.any():
        sel = frac >= frac.max() * 0.5
    return sel, mask


def baseline(window: list[np.ndarray], mask: np.ndarray) -> np.ndarray:
    m = mask > 0
    mid = window[len(window) // 2]
    px = mid[m].astype(np.float32)
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in window]
    motion = np.mean([np.abs(a - b)[m].mean() for a, b in zip(gray[1:], gray[:-1])])
    edges = cv2.Canny(gray[len(gray) // 2].astype(np.uint8), 60, 140)[m].mean() / 255
    thumb = cv2.resize(gray[len(gray) // 2], (16, 9), interpolation=cv2.INTER_AREA).ravel() / 255
    return np.concatenate([px.mean(0) / 255, px.std(0) / 255, [motion / 255, edges], thumb]).astype(np.float32)


def main() -> int:
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModel.from_pretrained(MODEL, attn_implementation="sdpa").eval().to(dev, torch.float16)
    rows = {"clip": [], "t": [], "zone": [], "glob": [], "base": []}
    for path in sorted(CLIPS.glob("clip*.mp4")):
        clip = path.stem
        frames, fps = load_frames(path)
        h, w = frames[0].shape[:2]
        sel, mask = zone_grid(clip, w, h)
        span = FRAMES * STEP
        starts = range(0, len(frames) - span + 1, int(round(HOP_S * fps)))
        for s in starts:
            window = frames[s:s + span:STEP]
            x = np.stack([cv2.cvtColor(cv2.resize(f, (SIZE, SIZE), interpolation=cv2.INTER_AREA),
                                       cv2.COLOR_BGR2RGB) for f in window]).astype(np.float32) / 255
            x = (x - MEAN) / STD
            x = torch.from_numpy(x.transpose(0, 3, 1, 2))[None].to(dev, torch.float16)
            with torch.no_grad():
                tok = model(pixel_values_videos=x, skip_predictor=True).last_hidden_state[0]
            tok = tok.float().cpu().numpy().reshape(FRAMES // 2, GRID, GRID, -1)
            rows["clip"].append(clip)
            rows["t"].append((s + span / 2) / fps)          # window centre (s)
            rows["zone"].append(tok[:, sel].mean(axis=(0, 1)))
            rows["glob"].append(tok.mean(axis=(0, 1, 2)))
            rows["base"].append(baseline(frames[s:s + span:STEP], mask))
        print(f"{clip}: {len(starts)} windows, zone tokens per step = {int(sel.sum())}", flush=True)
    np.savez_compressed(OUT, **{k: np.asarray(v) for k, v in rows.items()})
    print(f"saved {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
