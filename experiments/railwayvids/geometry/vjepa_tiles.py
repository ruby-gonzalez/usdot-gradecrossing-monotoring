"""Higher-resolution V-JEPA 2: each 1280x720 frame is split into 2x2 tiles of 640x360,
each fed to the encoder at 256x256, giving a 32x32 patch grid (40x22 source px per patch
instead of 80x45). Only tiles touching the danger zone are encoded.

Per recording: per-patch median reference over 20 windows. Per segment: one window per
second over the clip; we store the cosine distance of every patch to the reference.

    .venv-vjepa/bin/python experiments/railwayvids/geometry/vjepa_tiles.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import AutoModel

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "railwayvids"
WORK = ROOT / "data" / "railwayvids_work"
DS = ROOT / "data" / "railway_crossing_stops_v1"
OUT = WORK / "vjepa_tiles"
MODEL = "facebook/vjepa2-vitl-fpc64-256"
FRAMES, STEP, SIZE, G = 16, 4, 256, 16
TILES = [(0, 0), (0, 1), (1, 0), (1, 1)]          # (row, col) of 640x360 tiles
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def zone_tiles(rec: str) -> list[tuple[int, int]]:
    poly = np.asarray(json.loads((WORK / "zones" / f"{rec}.json").read_text())["vertices"], np.float32)
    mask = np.zeros((720, 1280), np.uint8)
    cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 255)
    mask = cv2.dilate(mask, np.ones((61, 61), np.uint8))             # include the "too close" surroundings
    return [(r, c) for r, c in TILES if mask[r * 360:(r + 1) * 360, c * 640:(c + 1) * 640].any()]


def encode(model, dev, frames: list[np.ndarray], tiles) -> np.ndarray:
    """frames: 16 BGR 1280x720 -> (len(tiles), 16, 16, D) unit-norm, time-averaged tokens."""
    batch = []
    for r, c in tiles:
        x = np.stack([cv2.cvtColor(cv2.resize(f[r * 360:(r + 1) * 360, c * 640:(c + 1) * 640], (SIZE, SIZE),
                                              interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB) for f in frames])
        batch.append(((x.astype(np.float32) / 255 - MEAN) / STD).transpose(0, 3, 1, 2))
    x = torch.from_numpy(np.stack(batch)).to(dev, torch.float16)
    with torch.no_grad():
        tok = model(pixel_values_videos=x, skip_predictor=True).last_hidden_state
    tok = tok.float().reshape(len(tiles), FRAMES // 2, G, G, -1).mean(1).cpu().numpy()
    return tok / (np.linalg.norm(tok, axis=-1, keepdims=True) + 1e-6)


def read_span(cap, start: int) -> list[np.ndarray] | None:
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    out = []
    for i in range(FRAMES * STEP):
        ok, f = cap.read()
        if not ok:
            return None
        if i % STEP == 0:
            out.append(f)
    return out


def to_grid(per_tile: np.ndarray, tiles) -> np.ndarray:
    """(T, 16, 16) per tile -> (32, 32) full grid, NaN where not encoded."""
    g = np.full((2 * G, 2 * G), np.nan, np.float32)
    for k, (r, c) in enumerate(tiles):
        g[r * G:(r + 1) * G, c * G:(c + 1) * G] = per_tile[k]
    return g


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModel.from_pretrained(MODEL, attn_implementation="sdpa").eval().to(dev, torch.float16)
    rows = list(csv.DictReader(open(DS / "annotations" / "segments.csv")))
    refs = {}
    for rec in sorted({r["recording"] for r in rows}):
        p = OUT / f"ref_{rec}.npz"
        tiles = zone_tiles(rec)
        if not p.exists():
            site, name = rec.split("_", 1)
            cap = cv2.VideoCapture(str(DATA / site / "unclipped" / f"{name}.MP4"))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            toks = [encode(model, dev, fr, tiles) for s in np.linspace(0, n - FRAMES * STEP - 2, 20).astype(int)
                    if (fr := read_span(cap, int(s))) is not None]
            ref = np.median(np.stack(toks), axis=0)
            ref /= np.linalg.norm(ref, axis=-1, keepdims=True) + 1e-6
            np.savez_compressed(p, ref=ref.astype(np.float16), tiles=np.array(tiles))
            print(f"reference {rec}: tiles {tiles}", flush=True)
        d = np.load(p)
        refs[rec] = (d["ref"].astype(np.float32), [tuple(t) for t in d["tiles"]])
    for i, r in enumerate(rows):
        p = OUT / f"seg_{r['segment_id']}.npz"
        if p.exists():
            continue
        ref, tiles = refs[r["recording"]]
        cap = cv2.VideoCapture(str(DS / r["clip_file"]))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ts, ds = [], []
        for s in range(0, max(1, n - FRAMES * STEP + 1), int(round(fps))):
            fr = read_span(cap, s)
            if fr is None:
                break
            tok = encode(model, dev, fr, tiles)
            ds.append(to_grid(1 - (tok * ref).sum(-1), tiles))
            ts.append((s + FRAMES * STEP / 2) / fps)
        np.savez_compressed(p, t=np.array(ts, np.float32), dist=np.stack(ds).astype(np.float16) if ds else np.zeros((0, 32, 32)))
        if (i + 1) % 20 == 0:
            print(f"segments {i + 1}/{len(rows)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
