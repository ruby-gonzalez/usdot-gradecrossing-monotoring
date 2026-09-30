"""Reference-anchored frame alignment (camera-shake compensation).

Every frame is registered directly to a fixed *anchor* image (the reference
the crossing was learned from), then warped into anchor coordinates. Because
the match is always frame -> anchor rather than frame -> previous frame, error
never accumulates, and the whole downstream pipeline (change detection, zone,
detector boxes) lives in one stable coordinate system.

Unlike warping only the ROI polygon, warping the *frame* also removes the
false change that shake would otherwise produce everywhere along edges.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import AlignmentConfig


@dataclass
class AlignResult:
    status: str               # "identity" | "aligned" | "held" | "failed" | "disabled"
    matrix: np.ndarray | None  # 2x3 affine mapping anchor coords -> current frame coords
    inliers: int = 0
    dx: float = 0.0
    dy: float = 0.0
    rotation: float = 0.0

    @property
    def ok(self) -> bool:
        return self.status in ("identity", "aligned", "held", "disabled")


class FrameAligner:
    def __init__(self, anchor_gray: np.ndarray, cfg: AlignmentConfig,
                 zone_mask: np.ndarray | None = None):
        self.cfg = cfg
        self.anchor = anchor_gray
        h, w = anchor_gray.shape
        self.size = (w, h)
        self.points = self._pick_points(zone_mask)
        self._anchor_stats = (float(anchor_gray.mean()), float(anchor_gray.std()) + 1e-3)
        self._last_good: AlignResult | None = None
        self._last_good_t = -1e9

    def _pick_points(self, zone_mask: np.ndarray | None) -> np.ndarray | None:
        cfg = self.cfg

        def detect(mask):
            return cv2.goodFeaturesToTrack(self.anchor, maxCorners=cfg.max_corners,
                                           qualityLevel=cfg.quality_level,
                                           minDistance=cfg.min_distance, mask=mask)

        pts = None
        if cfg.exclude_zone_features and zone_mask is not None:
            # Objects stop inside the zone; anchors outside it stay put.
            pts = detect(cv2.bitwise_not(zone_mask))
        if pts is None or len(pts) < cfg.min_points * 2:
            pts = detect(None)
        return pts

    def _normalize(self, gray: np.ndarray) -> np.ndarray:
        """Match global brightness/contrast to the anchor: LK assumes constant brightness."""
        mean, std = self._anchor_stats
        g = gray.astype(np.float32)
        g = (g - g.mean()) * (std / (g.std() + 1e-3)) + mean
        return np.clip(g, 0, 255).astype(np.uint8)

    def estimate(self, gray: np.ndarray, t: float = 0.0) -> AlignResult:
        """Estimate the camera pose of ``gray`` relative to the anchor.

        After a failed estimate the last good pose is reused (``held``) for up
        to ``hold_seconds``: the camera usually did not move, the estimate was
        just unlucky (a train covering the scenery, a lighting jump).
        """
        cfg = self.cfg
        if not cfg.enabled:
            return AlignResult("disabled", None)
        res = self._estimate(self._normalize(gray))
        if res.ok:
            self._last_good, self._last_good_t = res, t
            return res
        if self._last_good is not None and t - self._last_good_t <= cfg.hold_seconds:
            last = self._last_good
            return AlignResult("held", last.matrix, res.inliers, last.dx, last.dy, last.rotation)
        return res

    def _estimate(self, gray: np.ndarray) -> AlignResult:
        cfg = self.cfg
        if self.points is None or len(self.points) < cfg.min_points:
            return AlignResult("failed", None)

        cur, st, _ = cv2.calcOpticalFlowPyrLK(self.anchor, gray, self.points, None,
                                              winSize=(21, 21), maxLevel=3)
        if cur is None or st is None:
            return AlignResult("failed", None)
        good = st.ravel() == 1
        if good.sum() < cfg.min_points:
            return AlignResult("failed", None)

        # Forward/backward check drops points on moving objects and bad matches.
        back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self.anchor, cur[good], None,
                                                winSize=(21, 21), maxLevel=3)
        if back is None or st2 is None:
            return AlignResult("failed", None)
        fb = np.linalg.norm(back.reshape(-1, 2) - self.points[good].reshape(-1, 2), axis=1)
        keep = (st2.ravel() == 1) & (fb <= cfg.fb_max_error)
        src = self.points[good][keep]
        dst = cur[good][keep]
        if len(src) < cfg.min_points:
            return AlignResult("failed", None)

        m, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                             ransacReprojThreshold=cfg.ransac_threshold,
                                             maxIters=2000, confidence=0.995)
        if m is None or inl is None:
            return AlignResult("failed", None)
        n_in = int(inl.sum())
        if n_in < cfg.min_points or n_in / len(src) < cfg.min_inlier_ratio:
            return AlignResult("failed", None, n_in)

        dx, dy = float(m[0, 2]), float(m[1, 2])
        rot = float(np.arctan2(m[1, 0], m[0, 0]))
        scale = float(np.hypot(m[0, 0], m[1, 0]))
        max_t = cfg.max_translation_fraction * self.size[0]
        if (not np.isfinite(m).all() or abs(dx) > max_t or abs(dy) > max_t
                or abs(rot) > cfg.max_rotation_rad or not 0.9 <= scale <= 1.1):
            return AlignResult("failed", None, n_in, dx, dy, rot)

        # Largest displacement of the frame corners under the estimated motion.
        w, h = self.size
        corners = np.array([[0, 0], [w, 0], [0, h], [w, h]], np.float32)
        moved = corners @ m[:, :2].T + m[:, 2]
        if np.abs(moved - corners).max() < cfg.deadzone_px:
            return AlignResult("identity", None, n_in, dx, dy, rot)
        return AlignResult("aligned", m, n_in, dx, dy, rot)

    def warp(self, image: np.ndarray, result: AlignResult) -> np.ndarray:
        """Resample ``image`` into anchor coordinates."""
        if result.matrix is None:
            return image
        return cv2.warpAffine(image, result.matrix, self.size,
                              flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE)
