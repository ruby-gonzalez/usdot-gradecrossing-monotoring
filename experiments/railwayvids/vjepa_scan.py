"""Continuous V-JEPA 2 scan of every unclipped recording.

One window per second (16 frames, every 4th frame, ~2.1 s), decoded sequentially.
For each window we store the cosine distance of each of the 16x16 patch tokens to the
recording's reference (per-patch median, from vjepa_extract.py). Output per recording:
data/railwayvids_work/scan/<rec>.npz with `t` (window centre, s) and `dist` (W,16,16).

    .venv-vjepa/bin/python experiments/railwayvids/vjepa_scan.py
"""

from __future__ import annotations

import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import AutoModel

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "railwayvids"
WORK = ROOT / "data" / "railwayvids_work"
OUT = WORK / "scan"
MODEL = "facebook/vjepa2-vitl-fpc64-256"
FRAMES, STEP, SIZE, GRID, BATCH = 16, 4, 256, 16, 4
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def prep(f: np.ndarray) -> np.ndarray:
    x = cv2.cvtColor(cv2.resize(f, (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    return ((x.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModel.from_pretrained(MODEL, attn_implementation="sdpa").eval().to(dev, torch.float16)
    recs = sorted(DATA.glob("*/unclipped/*.MP4"))
    for path in recs:
        rec = f"{path.parts[-3]}_{path.stem}"
        out = OUT / f"{rec}.npz"
        if out.exists():
            continue
        ref = np.load(WORK / "vjepa" / f"ref_{rec}.npy").astype(np.float32)
        ref /= np.linalg.norm(ref, axis=-1, keepdims=True) + 1e-6
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        hop = int(round(fps))
        buf: deque[np.ndarray] = deque(maxlen=FRAMES)
        pending, times, dists = [], [], []
        tic, i = time.perf_counter(), 0

        def flush():
            x = torch.from_numpy(np.stack([np.stack(w) for w, _ in pending])).to(dev, torch.float16)
            with torch.no_grad():
                tok = model(pixel_values_videos=x, skip_predictor=True).last_hidden_state
            tok = tok.float().reshape(len(pending), FRAMES // 2, GRID, GRID, -1).mean(1).cpu().numpy()
            tok /= np.linalg.norm(tok, axis=-1, keepdims=True) + 1e-6
            dists.extend((1 - (tok * ref[None]).sum(-1)).astype(np.float16))
            times.extend(t for _, t in pending)
            pending.clear()

        while True:
            ok = cap.grab()
            if not ok:
                break
            if i % STEP == 0:
                ok, f = cap.retrieve()
                if ok:
                    buf.append(prep(f))
            # a window ends at frame i; emit one per second once the buffer is full
            if len(buf) == FRAMES and i % hop == 0:
                pending.append((list(buf), (i - FRAMES * STEP / 2) / fps))
                if len(pending) == BATCH:
                    flush()
            i += 1
        if pending:
            flush()
        np.savez_compressed(out, t=np.array(times, np.float32), dist=np.stack(dists))
        print(f"{rec}: {len(times)} windows in {time.perf_counter() - tic:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
