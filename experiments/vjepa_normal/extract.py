"""E29 step 0: per-second zone-patch features from V-JEPA 2 and ResNet-18, all 23 recordings.

V-JEPA 2 exactly as in the E5 scan (pipelines/common/vjepa.py): one window per second, 16 frames (every 4th),
256x256, 16x16 patch tokens averaged over time, unit-norm, 1024 dims.
ResNet-18 exactly as in E14 (experiments/anomaly/deep.py): ImageNet weights, layer2 + layer3 (384 dims) at 640x360,
pooled to the same 16x16 grid; every 8th frame, averaged over each V-JEPA window (+-32 frames around its centre).
Only patches that cover the area (rail zone + too-close areas, data/zones_v2) by >= 10% are kept.

    .venv-vjepa/bin/python experiments/vjepa_normal/extract.py          # resumable, one file per recording
Writes data/vjepa_normal/feats/<rec>.npz: t (W,), rows/cols (P,), rail_frac/area_frac (P,),
        vjepa (W, P, 1024) float16, resnet (W, P, 384) float16
"""

from __future__ import annotations

import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "anomaly"))
from pipelines.common.vjepa import FRAMES, GRID, STEP, VJepa  # noqa: E402

sys.argv_saved = list(sys.argv); sys.argv = [sys.argv[0]]
import deep as D  # noqa: E402

OUT = ROOT / "data" / "vjepa_normal" / "feats"
W1280, H720 = 1280, 720


def area_patches(rec):
    import json
    z = json.loads((ROOT / "data" / "zones_v2" / f"{rec}.json").read_text())
    rail = np.zeros((H720, W1280), np.uint8)
    cv2.fillPoly(rail, [np.round(np.float32(z["rail"])).astype(np.int32)], 1)
    area = rail.copy()
    for q in z["approach"]:
        cv2.fillPoly(area, [np.round(np.float32(q)).astype(np.int32)], 1)
    ph, pw = H720 / GRID, W1280 / GRID
    rf = np.zeros((GRID, GRID)); af = np.zeros((GRID, GRID))
    for r in range(GRID):
        for c in range(GRID):
            ys, xs = slice(int(r * ph), int((r + 1) * ph)), slice(int(c * pw), int((c + 1) * pw))
            rf[r, c] = rail[ys, xs].mean(); af[r, c] = area[ys, xs].mean()
    rows, cols = np.where(af >= 0.10)
    return rows, cols, rf[rows, cols], af[rows, cols]


def run(rec, vj, rn):
    site, name = rec.split("_", 1)
    cap = cv2.VideoCapture(str(ROOT / "data" / "railwayvids" / site / "unclipped" / f"{name}.MP4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    hop = max(1, int(round(fps)))
    rows, cols, rfrac, afrac = area_patches(rec)
    buf: deque = deque(maxlen=FRAMES)
    pend, vt, vfe = [], [], []
    rbatch, rtimes, rfe = [], [], []

    def vflush():
        tok = vj.encode([w for w, _ in pend])                                 # (B,16,16,1024) unit-norm
        vfe.append(tok[:, rows, cols].astype(np.float16)); vt.extend(t for _, t in pend); pend.clear()

    def rflush():
        x = torch.from_numpy(np.stack(rbatch)).permute(0, 3, 1, 2).float().div(255)
        x = ((x - D.MEAN) / D.STD).to(D.DEV)
        f = rn(x).permute(0, 2, 3, 1).numpy()                                  # (B,16,16,384)
        rfe.append(f[:, rows, cols].astype(np.float16)); rbatch.clear()

    i = 0
    while cap.grab():
        need_v, need_r = i % STEP == 0, i % D.EVERY == 0
        if need_v or need_r:
            ok, f = cap.retrieve()
            if ok:
                if need_v:
                    buf.append(vj.prep(f))
                if need_r:
                    rbatch.append(cv2.cvtColor(cv2.resize(f, D.ResNet.size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
                    rtimes.append(i / fps)
                    if len(rbatch) == 32:
                        rflush()
        if len(buf) == FRAMES and i % hop == 0:
            pend.append((list(buf), (i - FRAMES * STEP / 2) / fps))
            if len(pend) == 4:
                vflush()
        i += 1
    if pend:
        vflush()
    if rbatch:
        rflush()
    vt = np.array(vt); vfe = np.concatenate(vfe)
    rtimes = np.array(rtimes); rfe = np.concatenate(rfe).astype(np.float32)
    half = 32 / fps
    lo = np.searchsorted(rtimes, vt - half); hi = np.searchsorted(rtimes, vt + half, side="right")
    rwin = np.stack([rfe[a:max(b, a + 1)].mean(0) for a, b in zip(lo, hi)]).astype(np.float16)
    np.savez(OUT / f"{rec}.npz", t=vt.astype(np.float32), rows=rows, cols=cols, rail_frac=rfrac.astype(np.float32),
             area_frac=afrac.astype(np.float32), vjepa=vfe, resnet=rwin)
    return len(vt), len(rows)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    recs = [r.strip() for r in open(ROOT / "data" / "gael_eval" / "recordings.txt") if r.strip()]
    only = sys.argv_saved[1:]
    vj, rn = VJepa(), D.ResNet()
    for rec in recs:
        if (only and rec not in only) or (OUT / f"{rec}.npz").exists():
            continue
        tic = time.perf_counter()
        w, p = run(rec, vj, rn)
        print(f"{rec}: {w} windows, {p} area patches, {time.perf_counter() - tic:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
