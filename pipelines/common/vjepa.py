"""V-JEPA 2 (Meta, self-supervised, used frozen) as a 'something stopped here' detector.

Each window = 16 frames (every 4th frame, ~2.1 s at 30 fps), resized to 256x256 -> a 16x16 grid
of patch features (each patch ~80x45 px of a 1280x720 frame). The camera's 'normal' is the
per-patch median over `n_ref` windows spread across a reference video (by default the video
itself). For every window (one per second) we measure each patch's cosine distance to normal.
A candidate is a stretch where some zone patch stays at >= `threshold` for `persist`
consecutive windows (~3 s), merged across gaps <= `merge_gap` windows.
"""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np

MODEL = "facebook/vjepa2-vitl-fpc64-256"
FRAMES, STEP, SIZE, GRID = 16, 4, 256, 16
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class VJepa:
    def __init__(self, model: str = MODEL, device: str | None = None):
        import torch
        from transformers import AutoModel

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else
                                 "mps" if torch.backends.mps.is_available() else "cpu")
        self.dtype = torch.float16 if self.device != "cpu" else torch.float32
        self.model = AutoModel.from_pretrained(model, attn_implementation="sdpa").eval().to(self.device, self.dtype)

    @staticmethod
    def prep(frame: np.ndarray) -> np.ndarray:
        x = cv2.cvtColor(cv2.resize(frame, (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        return ((x.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)

    def encode(self, windows: list[list[np.ndarray]]) -> np.ndarray:
        """windows of 16 prepped frames -> (B, 16, 16, D) unit-norm, time-averaged patch tokens."""
        x = self.torch.from_numpy(np.stack([np.stack(w) for w in windows])).to(self.device, self.dtype)
        with self.torch.no_grad():
            tok = self.model(pixel_values_videos=x, skip_predictor=True).last_hidden_state
        tok = tok.float().reshape(len(windows), FRAMES // 2, GRID, GRID, -1).mean(1).cpu().numpy()
        return tok / (np.linalg.norm(tok, axis=-1, keepdims=True) + 1e-6)

    def reference(self, video: str, n_ref: int = 40) -> np.ndarray:
        """Per-patch median of n_ref windows spread over the video -> (16, 16, D) unit-norm."""
        cap = cv2.VideoCapture(str(video))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        toks = []
        for s in np.linspace(0, max(0, n - FRAMES * STEP - 2), n_ref).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(s))
            w = []
            for i in range(FRAMES * STEP):
                ok, f = cap.read()
                if not ok:
                    break
                if i % STEP == 0:
                    w.append(self.prep(f))
            if len(w) == FRAMES:
                toks.append(self.encode([w])[0])
        ref = np.median(np.stack(toks), axis=0)
        return ref / (np.linalg.norm(ref, axis=-1, keepdims=True) + 1e-6)

    def scan(self, video: str, ref: np.ndarray, hop_s: float = 1.0, batch: int = 4,
             max_seconds: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """One window per hop -> (window centre times (s), distances (W, 16, 16))."""
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        hop = max(1, int(round(hop_s * fps)))
        buf: deque = deque(maxlen=FRAMES)
        pending, times, dists, i = [], [], [], 0

        def flush():
            tok = self.encode([w for w, _ in pending])
            dists.extend(1 - (tok * ref[None]).sum(-1))
            times.extend(t for _, t in pending)
            pending.clear()

        while True:
            if max_seconds is not None and i / fps > max_seconds:
                break
            ok = cap.grab()
            if not ok:
                break
            if i % STEP == 0:
                ok, f = cap.retrieve()
                if ok:
                    buf.append(self.prep(f))
            if len(buf) == FRAMES and i % hop == 0:
                pending.append((list(buf), (i - FRAMES * STEP / 2) / fps))
                if len(pending) == batch:
                    flush()
            i += 1
        if pending:
            flush()
        return np.array(times, np.float32), np.stack(dists).astype(np.float32)


def zone_grid(zone_mask: np.ndarray, min_frac: float = 0.3) -> np.ndarray:
    """Zone mask (video resolution) -> bool 16x16 patch grid."""
    small = cv2.resize(zone_mask, (SIZE, SIZE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    return small.reshape(GRID, SIZE // GRID, GRID, SIZE // GRID).mean(axis=(1, 3)) >= min_frac


def persistence_candidates(times: np.ndarray, dist: np.ndarray, grid: np.ndarray, threshold: float = 0.25,
                           persist: int = 3, merge_gap: int = 2) -> list[dict]:
    """Stretches where some zone patch stayed >= threshold for `persist` consecutive windows."""
    dz = dist[:, grid]
    if len(dz) < persist:
        return []
    run = np.stack([dz[i:i + persist].min(axis=0) for i in range(len(dz) - persist + 1)])
    score = run.max(axis=1)
    groups: list[list[int]] = []
    for w in np.where(score >= threshold)[0]:
        if groups and w - groups[-1][-1] <= merge_gap + 1:
            groups[-1].append(int(w))
        else:
            groups.append([int(w)])
    zi = np.argwhere(grid)
    out = []
    for g in groups:
        best = g[int(np.argmax(score[g]))]
        r, c = zi[int(run[best].argmax())]
        out.append({"start": round(float(times[g[0]]) - 1.0, 2),
                    "end": round(float(times[min(g[-1] + persist - 1, len(times) - 1)]) + 1.0, 2),
                    "peak_score": round(float(score[g].max()), 3), "patch_row_col": [int(r), int(c)],
                    "alarm_at": round(float(times[min(g[0] + persist - 1, len(times) - 1)]), 2)})
    return out
