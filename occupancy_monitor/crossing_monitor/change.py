"""Cell-wise change detection against the empty-crossing reference.

Each working frame is split into ``cell_size`` squares and each cell is
compared with the same cell of the reference. The tests are chosen so that
*illumination* (sun/cloud, dusk, shadows, headlight wash) is ignored while
*objects* are caught:

* **Ratio roughness** (main structural test). Illumination multiplies the
  scene by a *smooth* factor, so ``log(current) - log(reference)`` is smooth
  inside a shadow or lit area. An object replaces the scene with unrelated
  content, so the log ratio becomes *rough*. Roughness is the high-pass
  magnitude of the log ratio, summarised per cell by a high percentile so an
  object covering only part of a cell still counts, while a thin shadow edge
  does not.
* **NCC** (zero-mean normalised cross-correlation) on textured cells: must
  also have dropped for a textured cell to count as changed. Gain/offset
  invariant, so it confirms a real texture change.
* **Brightness** (after global gain compensation) and **chromaticity**
  (normalised r,g — unlike Lab it is invariant to shading) for flat cells.
  Brightness alone is ambiguous (flat object vs. shadow): such cells are
  "changed" but not "structural"; a region needs some structural evidence to
  raise an ALARM (``occupancy.require_structure``).
* Cells mostly black or blown out cannot be judged: **uncertain**,
  neither starting nor resetting occupancy timers.

The interface is small on purpose, so a learned per-cell classifier
(e.g. Pamuła & Pamuła 2021's occupied/empty patch CNN) can replace it.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from .config import ChangeConfig

_EPS = 1e-6


@dataclass
class ChangeResult:
    changed: np.ndarray      # bool (rows, cols)
    uncertain: np.ndarray    # bool
    structural: np.ndarray   # bool: changed through texture/colour, not brightness alone
    ncc: np.ndarray          # float, NaN where not textured
    roughness: np.ndarray    # per-cell ratio roughness (log units)
    log_ratio: np.ndarray    # gain-compensated log brightness ratio
    chroma: np.ndarray       # normalised-rg distance x100
    gain: float              # global brightness gain current / reference

    @property
    def clear(self) -> np.ndarray:
        return ~self.changed & ~self.uncertain


def _cells(img: np.ndarray, cs: int) -> np.ndarray:
    h, w = img.shape[:2]
    rows, cols = h // cs, w // cs
    img = img[: rows * cs, : cols * cs]
    if img.ndim == 2:
        return img.reshape(rows, cs, cols, cs).transpose(0, 2, 1, 3).reshape(rows, cols, cs * cs)
    c = img.shape[2]
    return img.reshape(rows, cs, cols, cs, c).transpose(0, 2, 1, 3, 4).reshape(rows, cols, cs * cs, c)


class _Prepared:
    """Per-image quantities reused across the tests."""

    def __init__(self, bgr: np.ndarray, cfg: ChangeConfig, cs: int):
        raw = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        bad = (raw <= cfg.dark_level) | (raw >= cfg.glare_level)
        self.blinded = _cells(bad, cs).mean(axis=2) >= cfg.blinded_fraction
        img = bgr
        if cfg.pre_blur:
            img = cv2.GaussianBlur(bgr, (cfg.pre_blur, cfg.pre_blur), 0)
        img = img.astype(np.float32)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        self.log = np.log(gray + cfg.log_offset)
        g = _cells(gray, cs)
        self.mean = g.mean(axis=2)
        self.zero = g - self.mean[..., None]
        self.std = np.sqrt((self.zero ** 2).mean(axis=2))
        s = img.sum(axis=2) + _EPS
        rg = np.stack([img[..., 2] / s, img[..., 1] / s], axis=2)   # r, g chromaticity
        self.rg = _cells(rg, cs).mean(axis=2) * 100.0


def _roughness(log_img: np.ndarray, cfg: ChangeConfig, cs: int) -> np.ndarray:
    k = cfg.rough_window
    high = np.abs(log_img - cv2.blur(log_img, (k, k)))
    return np.percentile(_cells(high, cs), cfg.rough_percentile, axis=2)


class CellChangeDetector:
    def __init__(self, cfg: ChangeConfig, cell_size: int):
        self.cfg = cfg
        self.cs = cell_size
        self._ref_version: int | None = None
        self._ref: _Prepared | None = None
        self._ref_rough: np.ndarray | None = None

    def _reference(self, ref_bgr: np.ndarray, version: int) -> _Prepared:
        if self._ref_version != version or self._ref is None:
            self._ref = _Prepared(ref_bgr, self.cfg, self.cs)
            self._ref_rough = _roughness(self._ref.log, self.cfg, self.cs)
            self._ref_version = version
        return self._ref

    def compute(self, cur_bgr: np.ndarray, ref_bgr: np.ndarray, ref_version: int,
                gain_mask: np.ndarray | None = None) -> ChangeResult:
        """Compare an aligned working frame with the reference.

        ``gain_mask`` (bool cells) selects cells trusted to be empty for the
        global gain estimate; default: all cells (the median is robust while
        objects cover less than half of the frame).
        """
        cfg = self.cfg
        ref = self._reference(ref_bgr, ref_version)
        cur = _Prepared(cur_bgr, cfg, self.cs)

        log_raw = np.log(cur.mean + cfg.log_offset) - np.log(ref.mean + cfg.log_offset)
        sel = gain_mask if gain_mask is not None and gain_mask.sum() >= 8 else np.ones_like(cur.mean, bool)
        log_gain = float(np.median(log_raw[sel]))
        log_ratio = log_raw - log_gain

        rough = _roughness(cur.log - ref.log, cfg, self.cs)
        rough_structural = rough > np.maximum(cfg.rough_abs, cfg.rough_rel * self._ref_rough)

        textured = (ref.std >= cfg.texture_std) & (cur.std >= cfg.texture_std * 0.5)
        ncc_all = (cur.zero * ref.zero).mean(axis=2) / (cur.std * ref.std + _EPS)
        ncc = np.where(textured, ncc_all, np.nan).astype(np.float32)

        bright_enough = np.minimum(cur.mean, ref.mean) >= cfg.chroma_min_intensity
        chroma = np.where(bright_enough, np.linalg.norm(cur.rg - ref.rg, axis=2), 0.0)
        colour = chroma > cfg.chroma

        blinded = cur.blinded

        # Structural change: rough ratio, and — where there is texture to
        # correlate — the texture correlation must have dropped too.
        ncc_dropped = ~textured | (ncc_all < cfg.ncc_clear)
        structural = ((rough_structural & ncc_dropped) | colour) & ~blinded
        brightness = (np.abs(log_ratio) > cfg.flat_log_ratio) & ~blinded
        changed = structural | brightness

        # Texture decorrelated but the ratio is smooth: typically a sharp
        # shadow edge. Don't count it, don't clear it either.
        uncertain = (blinded | (textured & (ncc_all < cfg.ncc_changed))) & ~changed

        return ChangeResult(changed, uncertain, structural, ncc, rough, log_ratio,
                            chroma.astype(np.float32), float(np.exp(log_gain)))


class CellMotion:
    """Per-cell "is this content moving?" from a short frame history."""

    def __init__(self, cell_size: int, lag_seconds: float, threshold: float, spread: int = 1):
        self.cs = cell_size
        self.lag = lag_seconds
        self.threshold = threshold
        self.kernel = np.ones((2 * spread + 1, 2 * spread + 1), np.uint8) if spread > 0 else None
        self.history: deque[tuple[float, np.ndarray]] = deque()

    def reset(self) -> None:
        self.history.clear()

    def compute(self, aligned_bgr: np.ndarray, t: float) -> np.ndarray:
        gray = cv2.GaussianBlur(cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
        if not self.history or t - self.history[-1][0] >= self.lag / 4:
            self.history.append((t, gray))
        # Keep exactly one frame that is at least ``lag`` old at the front.
        while len(self.history) >= 2 and t - self.history[1][0] >= self.lag:
            self.history.popleft()
        rows, cols = gray.shape[0] // self.cs, gray.shape[1] // self.cs
        if t - self.history[0][0] < self.lag:
            return np.zeros((rows, cols), bool)
        diff = _cells(np.abs(gray - self.history[0][1]), self.cs).mean(axis=2)
        moving = diff > self.threshold
        if self.kernel is not None and moving.any():
            moving = cv2.dilate(moving.astype(np.uint8), self.kernel).astype(bool)
        return moving
