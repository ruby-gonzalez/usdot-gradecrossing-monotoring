"""E14: simpler "something stays changed in the danger zone" detectors, in the exact slot V-JEPA had.

Every method produces what the V-JEPA scan produced: for each 1-s window of a recording (the same
window centres as data/railwayvids_work/scan/<rec>.npz, each spanning +-32 frames) a 16x16 grid of
per-patch scores (patch = 80x45 px of the 1280x720 frame). Candidates, gating and scoring are then
identical for all methods (evaluate.py).

  pixel        grey-level |window mean - normal| per patch; normal = per-pixel median of 40 windows spread
               over the recording (the same kind of "normal" V-JEPA got)
  occupancy    our occupancy monitor (occupancy_monitor/crossing_monitor): longest dwell timer (s) per patch;
               timers count only while a cell differs from the reference and is not moving;
               reference = the recording's median image, selective update on, no detector
  dualbg       dual background model (abandoned-object detection): two MOG2 models, slow and fast, both
               primed with the recording's median image; static = foreground for the slow model only
  subsense     SuBSENSE foreground share per patch, from the masks of Gael's pipeline run (data/gael_eval)
  handcrafted  per-patch gradient-orientation histogram (2x2 cells x 9 bins) + uniform LBP (10 bins) +
               hue/saturation histogram (16 bins); cosine distance to the per-patch median of 40 windows

    .venv-vjepa/bin/python experiments/anomaly/extract.py --method pixel --recording 10th_DSCF0270
Output: data/anomaly/<method>/<recording>.npz  (t, dist (W,16,16), ms_per_frame)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "railwayvids"
WORK = ROOT / "data" / "railwayvids_work"
OUT = ROOT / "data" / "anomaly"
G = 16
SAMPLE = {"pixel": 8, "handcrafted": 8, "occupancy": 5, "dualbg": 5, "subsense": 4}   # use every k-th frame
cv2.setNumThreads(2)


def video_path(rec):
    site, name = rec.split("_", 1)
    return DATA / site / "unclipped" / f"{name}.MP4"


def patch_mean(img: np.ndarray) -> np.ndarray:
    """(H, W) float image -> (16, 16) per-patch mean."""
    return cv2.resize(img.astype(np.float32), (G, G), interpolation=cv2.INTER_AREA)


# ------------------------------------------------------------------ per-frame features
class Pixel:
    stateful = False

    def frame(self, f):
        return cv2.cvtColor(cv2.resize(f, (640, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)

    @staticmethod
    def distance(win, ref):                       # win/ref: mean grey images
        return patch_mean(np.abs(win - ref)) / 255.0


_LBP_LUT = None


def _uniform_lut():
    global _LBP_LUT
    if _LBP_LUT is None:
        lut = np.zeros(256, np.int64)
        for c in range(256):
            bits = [(c >> i) & 1 for i in range(8)]
            trans = sum(bits[i] != bits[(i + 1) % 8] for i in range(8))
            lut[c] = sum(bits) if trans <= 2 else 9
        _LBP_LUT = lut
    return _LBP_LUT


class Handcrafted:
    """Frame -> (16, 16, 62) histogram features; 640x352 working size, patches 40x22, sub-cells 20x11."""
    stateful = False
    W, H = 640, 352

    def frame(self, f):
        img = cv2.resize(f, (self.W, self.H), interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
        mag, ang = np.sqrt(gx ** 2 + gy ** 2), (np.arctan2(gy, gx) % np.pi)
        obin = np.minimum((ang / np.pi * 9).astype(np.int64), 8)
        ys, xs = np.mgrid[0:self.H, 0:self.W]
        sub = (ys // 11) * 32 + (xs // 20)                                         # 32x32 sub-cells
        hog = np.bincount((sub * 9 + obin).ravel(), mag.ravel(), 32 * 32 * 9).reshape(32, 32, 9)
        hog = hog.reshape(16, 2, 16, 2, 9).transpose(0, 2, 1, 3, 4).reshape(16, 16, 36)
        # uniform LBP, 8 neighbours radius 1
        gi = g.astype(np.int16)
        c = gi[1:-1, 1:-1]
        code = np.zeros_like(c, np.int64)
        for k, (dy, dx) in enumerate([(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]):
            code |= (gi[1 + dy:self.H - 1 + dy, 1 + dx:self.W - 1 + dx] >= c).astype(np.int64) << k
        lbp = np.full((self.H, self.W), 9, np.int64); lbp[1:-1, 1:-1] = _uniform_lut()[code]
        patch = (ys // 22) * 16 + (xs // 40)
        lbph = np.bincount((patch * 10 + lbp).ravel(), minlength=256 * 10).reshape(16, 16, 10).astype(np.float32)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hb = np.minimum(hsv[..., 0].astype(np.int64) * 8 // 180, 7); sb = (hsv[..., 1] >= 64).astype(np.int64)
        colh = np.bincount((patch * 16 + hb * 2 + sb).ravel(), minlength=256 * 16).reshape(16, 16, 16).astype(np.float32)

        def norm(x):
            return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-6)
        return np.concatenate([norm(hog), norm(lbph), norm(colh)], -1) / np.sqrt(3)

    @staticmethod
    def distance(win, ref):
        a = win / (np.linalg.norm(win, axis=-1, keepdims=True) + 1e-6)
        b = ref / (np.linalg.norm(ref, axis=-1, keepdims=True) + 1e-6)
        return 1 - (a * b).sum(-1)


class Occupancy:
    stateful = True

    def __init__(self, rec, size):
        sys.path.insert(0, str(ROOT / "occupancy_monitor"))
        from crossing_monitor.config import MonitorConfig
        from crossing_monitor.pipeline import CrossingMonitor
        from crossing_monitor.zone import load_polygon
        ref = cv2.imread(str(WORK / "refs" / f"{rec}.png"))
        self.mon = CrossingMonitor(MonitorConfig.load(overrides={}), load_polygon(WORK / "zones" / f"{rec}.json"),
                                   size, [ref], event_sink=lambda e: None)
        self._idx = None

    def frame(self, f, t):
        """Per patch: the longest running dwell timer (s) of its cells. Timers only count while a cell
        differs from the reference AND is not moving (the monitor's stability gate); traffic holds them."""
        self.mon.process(f, t)
        occ = self.mon.timers.occ
        if self._idx is None:
            cs = self.mon.cfg.frame.cell_size
            sx, sy = 1280 / self.mon.work_size[0], 720 / self.mon.work_size[1]
            rr, cc = np.mgrid[0:occ.shape[0], 0:occ.shape[1]]
            pr = np.minimum(((rr + 0.5) * cs * sy / 45).astype(int), G - 1)
            pc = np.minimum(((cc + 0.5) * cs * sx / 80).astype(int), G - 1)
            self._idx = (pr * G + pc).ravel()
        out = np.zeros(G * G, np.float32)
        np.maximum.at(out, self._idx, occ.ravel())
        return out.reshape(G, G)


class DualBG:
    """Porikli-style dual background: long-term (slow) and short-term (fast) MOG2 at ~5 fps."""
    stateful = True
    LONG, SHORT = 0.002, 0.04      # learning rates per processed frame: ~100 s and ~5 s time constants at 5 fps

    def __init__(self, rec, size):
        self.long = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=True)
        self.short = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=True)
        ref = cv2.resize(cv2.imread(str(WORK / "refs" / f"{rec}.png")), (640, 360), interpolation=cv2.INTER_AREA)
        for _ in range(30):                                   # prime both with the "empty" view
            self.long.apply(ref, learningRate=0.2); self.short.apply(ref, learningRate=0.2)

    def frame(self, f, t):
        x = cv2.resize(f, (640, 360), interpolation=cv2.INTER_AREA)
        fl = self.long.apply(x, learningRate=self.LONG) == 255      # 127 = shadow -> background
        fs = self.short.apply(x, learningRate=self.SHORT) == 255
        static = (fl & ~fs).astype(np.uint8)
        static = cv2.morphologyEx(static, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        return patch_mean(static)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=list(SAMPLE))
    ap.add_argument("--recording", required=True)
    args = ap.parse_args()
    rec, method = args.recording, args.method
    out = OUT / method / f"{rec}.npz"
    if out.exists():
        print(f"{method} {rec}: exists"); return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    scan = np.load(WORK / "scan" / f"{rec}.npz")
    centres = scan["t"].astype(np.float64)
    if method == "subsense":
        src = ROOT / "data" / "gael_eval" / "default" / "masks" / f"{rec}.mkv"
        if not (ROOT / "data" / "gael_eval" / "default" / f"{rec}.done").exists():
            print(f"subsense {rec}: Gael run not finished, skipped"); return 0
    cap = cv2.VideoCapture(str(src if method == "subsense" else video_path(rec)))
    fps = cv2.VideoCapture(str(video_path(rec))).get(cv2.CAP_PROP_FPS) or 30.0
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    half = 32 / fps
    model = {"pixel": Pixel, "handcrafted": Handcrafted}.get(method)
    model = model() if model else {"occupancy": Occupancy, "dualbg": DualBG}.get(method, lambda *a: None)(rec, size)
    k, times, feats, spent, nproc = 0, [], [], 0.0, 0
    while True:
        if not cap.grab():
            break
        if k % SAMPLE[method] == 0:
            ok, f = cap.retrieve()
            if not ok:
                break
            t = k / fps
            tic = time.perf_counter()
            if method == "subsense":
                m = f[:, :, 0] if f.ndim == 3 else f
                x = patch_mean((m > 127).astype(np.float32))
            elif model.stateful:
                x = model.frame(f, t)
            else:
                x = model.frame(f)
            spent += time.perf_counter() - tic; nproc += 1
            times.append(t); feats.append(x)
        k += 1
    times = np.array(times); feats = np.stack(feats)
    # window aggregation: mean of the sampled frames within +-32 frames of each V-JEPA window centre
    lo = np.searchsorted(times, centres - half); hi = np.searchsorted(times, centres + half, side="right")
    win = np.stack([feats[a:max(b, a + 1)].mean(0) for a, b in zip(lo, hi)])
    if method in ("pixel", "handcrafted"):
        idx = np.linspace(0, len(win) - 1, 40).round().astype(int)
        ref = np.median(win[idx], axis=0)
        dist = np.stack([model.distance(w, ref) for w in win])
    else:
        dist = win
    np.savez_compressed(out, t=centres.astype(np.float32), dist=dist.astype(np.float32),
                        ms_per_frame=1000 * spent / max(1, nproc))
    print(f"{method} {rec}: {len(win)} windows, {1000 * spent / max(1, nproc):.1f} ms per processed frame", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
