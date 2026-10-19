"""E14 methods 6-7: pretrained image features and standard industrial anomaly detectors in V-JEPA's slot.

Same windows, 16x16 grid and 40 reference windows as V-JEPA (see extract.py). Frames: every 8th frame,
window feature = mean over the frames of the window (V-JEPA averages its tokens over time as well).

Backbones (ImageNet / self-supervised, used frozen; nothing trained on our data):
  resnet18  torchvision ImageNet weights; layer2 + layer3 maps, 3x3 local averaging, concatenated
            (the PatchCore recipe), 384 dims; input 640x360
  dinov2    facebook/dinov2-small patch tokens, 384 dims; input 448x252 (32x18 patches)
Both are average-pooled to the 16x16 grid (80x45 px per cell).

Scores written (data/anomaly/<name>/<rec>.npz):
  resnet_cos / dino_cos   cosine distance to the per-patch median of the 40 reference windows (as V-JEPA)
  patchcore / dino_patchcore
                          PatchCore: L2 distance to the nearest feature in a memory bank of "normal"
                          patch features (any position) of this camera
  padim                   PaDiM: per-position Gaussian (100 random feature dims, Ledoit-Wolf covariance),
                          Mahalanobis distance
"Normal" for the bank / Gaussians: at each position, the 20 of the 40 reference windows closest to that
position's median (the median is robust to a passing car; a nearest-neighbour bank is not).

    .venv-vjepa/bin/python experiments/anomaly/deep.py --backbone resnet18 [--recordings ...]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "railwayvids"
WORK = ROOT / "data" / "railwayvids_work"
OUT = ROOT / "data" / "anomaly"
G, EVERY, NREF, NCLEAN = 16, 8, 40, 20
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
try:                                                    # python.org builds ship without CA certificates
    import certifi
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
except ImportError:
    pass
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


class ResNet:
    size = (640, 360)

    def __init__(self):
        from torchvision.models import ResNet18_Weights, resnet18
        m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).eval().to(DEV)
        self.m = m

    @torch.no_grad()
    def __call__(self, x):
        m = self.m
        x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
        l2 = m.layer2(m.layer1(x)); l3 = m.layer3(l2)
        l2 = F.avg_pool2d(l2, 3, 1, 1); l3 = F.avg_pool2d(l3, 3, 1, 1)
        l3 = F.interpolate(l3, size=l2.shape[-2:], mode="bilinear", align_corners=False)
        return F.adaptive_avg_pool2d(torch.cat([l2, l3], 1).cpu(), (G, G))    # (B, 384, 16, 16); MPS can't pool 45->16


class Dino:
    size = (448, 252)

    def __init__(self):
        from transformers import AutoModel
        self.m = AutoModel.from_pretrained("facebook/dinov2-small").eval().to(DEV)

    @torch.no_grad()
    def __call__(self, x):
        tok = self.m(pixel_values=x).last_hidden_state[:, 1:]                   # drop CLS
        b, n, c = tok.shape
        tok = tok.transpose(1, 2).reshape(b, c, 252 // 14, 448 // 14)
        return F.adaptive_avg_pool2d(tok.cpu(), (G, G))


def window_features(model, rec):
    site, name = rec.split("_", 1)
    cap = cv2.VideoCapture(str(DATA / site / "unclipped" / f"{name}.MP4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    times, feats, batch, bt, k, spent, n = [], [], [], [], 0, 0.0, 0

    def flush():
        nonlocal spent, n
        x = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).float().div(255)
        x = ((x - MEAN) / STD).to(DEV)
        tic = time.perf_counter()
        f = model(x)
        if DEV == "mps":
            torch.mps.synchronize()
        spent += time.perf_counter() - tic; n += len(batch)
        feats.append(f.permute(0, 2, 3, 1).float().cpu().numpy()); times.extend(bt); batch.clear(); bt.clear()
    while cap.grab():
        if k % EVERY == 0:
            ok, f = cap.retrieve()
            if ok:
                batch.append(cv2.cvtColor(cv2.resize(f, model.size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
                bt.append(k / fps)
                if len(batch) == 32:
                    flush()
        k += 1
    if batch:
        flush()
    times, feats = np.array(times), np.concatenate(feats)
    centres = np.load(WORK / "scan" / f"{rec}.npz")["t"].astype(np.float64)
    half = 32 / fps
    lo = np.searchsorted(times, centres - half); hi = np.searchsorted(times, centres + half, side="right")
    win = np.stack([feats[a:max(b, a + 1)].mean(0) for a, b in zip(lo, hi)])     # (W, 16, 16, C)
    return centres, win.astype(np.float32), 1000 * spent / max(1, n)


def unit(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-6)


def scores(win):
    idx = np.linspace(0, len(win) - 1, NREF).round().astype(int)
    ref = win[idx]                                                                # (40, 16, 16, C)
    med = unit(np.median(unit(ref), axis=0))
    cos = 1 - (unit(win) * med[None]).sum(-1)
    # clean normal set per position
    d_ref = 1 - (unit(ref) * med[None]).sum(-1)                                  # (40, 16, 16)
    keep = np.argsort(d_ref, axis=0)[:NCLEAN]                                    # (20, 16, 16)
    clean = np.take_along_axis(ref, keep[..., None], axis=0)                     # (20, 16, 16, C)
    # PatchCore: nearest neighbour in the bank of all clean patches (any position)
    bank = torch.from_numpy(clean.reshape(-1, clean.shape[-1])).to(DEV)
    q = torch.from_numpy(win.reshape(-1, win.shape[-1])).to(DEV)
    nn = torch.cat([torch.cdist(q[i:i + 8192], bank).min(1).values for i in range(0, len(q), 8192)]).cpu().numpy()
    pc = nn.reshape(win.shape[:3])
    # PaDiM: per-position Gaussian on 100 random dims
    from sklearn.covariance import LedoitWolf
    rng = np.random.default_rng(0)
    dims = rng.choice(win.shape[-1], 100, replace=False)
    pad = np.zeros(win.shape[:3], np.float32)
    for r in range(G):
        for c in range(G):
            X = clean[:, r, c, dims].astype(np.float64)
            lw = LedoitWolf().fit(X)
            diff = win[:, r, c, dims] - lw.location_
            pad[:, r, c] = np.sqrt(np.einsum("ij,jk,ik->i", diff, lw.precision_, diff).clip(0))
    return cos, pc, pad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=["resnet18", "dinov2"], required=True)
    ap.add_argument("--recordings", nargs="*")
    args = ap.parse_args()
    recs = args.recordings or [r.strip() for r in open(ROOT / "data" / "gael_eval" / "recordings.txt") if r.strip()]
    model = ResNet() if args.backbone == "resnet18" else Dino()
    names = ("resnet_cos", "patchcore", "padim") if args.backbone == "resnet18" else ("dino_cos", "dino_patchcore", None)
    for rec in recs:
        if all(n is None or (OUT / n / f"{rec}.npz").exists() for n in names):
            continue
        tic = time.perf_counter()
        t, win, ms = window_features(model, rec)
        cos, pc, pad = scores(win)
        for n, d in zip(names, (cos, pc, pad)):
            if n is None:
                continue
            (OUT / n).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(OUT / n / f"{rec}.npz", t=t.astype(np.float32), dist=d.astype(np.float32), ms_per_frame=ms)
        print(f"{args.backbone} {rec}: {len(win)} windows, backbone {ms:.1f} ms/frame ({DEV}), {time.perf_counter() - tic:.0f} s total", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
