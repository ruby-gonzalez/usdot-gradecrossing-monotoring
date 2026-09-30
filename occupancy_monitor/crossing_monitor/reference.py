"""The empty-crossing reference: bootstrapping, selective update, day/night bank.

Why a reference instead of an adaptive background subtractor: SuBSENSE/MOG2
keep learning, so a car that stops is gradually absorbed into the background
and disappears from the mask while it is still on the tracks. Here the
reference is only updated in cells that are currently judged *clear* (and not
under a detector box), so a stopped object can never be learned — while slow
illumination drift in empty areas is still tracked.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .alignment import FrameAligner
from .config import AlignmentConfig, ReferenceConfig


@dataclass
class Reference:
    image: np.ndarray           # float32 BGR, working size; the live (slowly updated) reference
    anchor_gray: np.ndarray     # uint8, fixed at creation: alignment anchor
    name: str = "reference"
    version: int = 0
    _pending_dt: float = field(default=0.0, repr=False)

    @classmethod
    def from_bgr(cls, bgr: np.ndarray, name: str = "reference") -> "Reference":
        return cls(bgr.astype(np.float32), cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), name)

    def bgr_u8(self) -> np.ndarray:
        return np.clip(self.image, 0, 255).astype(np.uint8)

    def save(self, path: str | Path) -> None:
        cv2.imwrite(str(path), self.bgr_u8())

    def update(self, aligned_bgr: np.ndarray, cell_mask: np.ndarray, cell_size: int,
               dt: float, cfg: ReferenceConfig, interval: float = 0.5) -> None:
        """Blend the current frame into the reference where ``cell_mask`` is True.

        Updates are batched every ``interval`` seconds (same time constant,
        far fewer reference-statistic recomputations downstream).
        """
        self._pending_dt += dt
        if self._pending_dt < interval or not cell_mask.any():
            return
        alpha = min(1.0, self._pending_dt / max(cfg.update_time_constant, 1e-3))
        self._pending_dt = 0.0
        pix = np.kron(cell_mask.astype(np.uint8), np.ones((cell_size, cell_size), np.uint8)).astype(bool)
        h, w = self.image.shape[:2]
        full = np.zeros((h, w), bool)
        full[: pix.shape[0], : pix.shape[1]] = pix
        cur = aligned_bgr.astype(np.float32)
        self.image[full] += alpha * (cur[full] - self.image[full])
        self.version += 1


class Bootstrapper:
    """Temporal median over a short window: moving traffic vanishes, the scene stays.

    Anything that stays still for the whole window (a car already stalled
    when monitoring starts) is baked into the reference — so for deployment a
    verified-empty reference image per camera (``make-reference``) is
    preferred. The pipeline reports INITIALIZING while this runs.
    """

    def __init__(self, cfg: ReferenceConfig, align_cfg: AlignmentConfig,
                 zone_mask: np.ndarray | None):
        self.cfg = cfg
        self.align_cfg = align_cfg
        self.zone_mask = zone_mask
        self.samples: list[np.ndarray] = []
        self.aligner: FrameAligner | None = None
        self.started: float | None = None
        self.last_sample: float = -1e9

    def add(self, bgr: np.ndarray, t: float) -> Reference | None:
        if self.started is None:
            self.started = t
            self.aligner = FrameAligner(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), self.align_cfg, self.zone_mask)
        if t - self.last_sample >= self.cfg.bootstrap_interval:
            res = self.aligner.estimate(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), t)
            if res.ok:
                self.samples.append(self.aligner.warp(bgr, res))
                self.last_sample = t
        if t - self.started >= self.cfg.bootstrap_seconds and len(self.samples) >= 3:
            median = np.median(np.stack(self.samples), axis=0).astype(np.uint8)
            return Reference.from_bgr(median, "bootstrap")
        return None

    @property
    def progress(self) -> float:
        if self.started is None:
            return 0.0
        return min(1.0, (self.last_sample - self.started) / max(self.cfg.bootstrap_seconds, 1e-3))


class ReferenceBank:
    """One or more references (e.g. day / dusk / night); the best match is active.

    Selection compares a small grayscale thumbnail by NCC (scene structure,
    e.g. which lamps are lit) penalised by overall brightness mismatch.
    """

    def __init__(self, refs: list[Reference]):
        if not refs:
            raise ValueError("ReferenceBank needs at least one reference")
        self.refs = refs
        self.active = 0
        self._last_select = -1e9

    @property
    def current(self) -> Reference:
        return self.refs[self.active]

    def maybe_select(self, bgr: np.ndarray, t: float, interval: float) -> bool:
        """Re-pick the active reference; returns True if it changed."""
        if len(self.refs) == 1 or t - self._last_select < interval:
            return False
        self._last_select = t
        thumb = _thumb(bgr)
        scores = [_match_score(thumb, _thumb(r.bgr_u8())) for r in self.refs]
        best = int(np.argmax(scores))
        changed = best != self.active
        self.active = best
        return changed


def _thumb(bgr: np.ndarray) -> np.ndarray:
    return cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32)


def _match_score(a: np.ndarray, b: np.ndarray) -> float:
    za, zb = a - a.mean(), b - b.mean()
    ncc = float((za * zb).mean() / (za.std() * zb.std() + 1e-6))
    brightness = abs(np.log(a.mean() + 1) - np.log(b.mean() + 1))
    return ncc - brightness


def load_reference_image(path: str | Path, work_size: tuple[int, int]) -> Reference:
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    if (img.shape[1], img.shape[0]) != work_size:
        img = cv2.resize(img, work_size, interpolation=cv2.INTER_AREA)
    return Reference.from_bgr(img, Path(path).stem)
