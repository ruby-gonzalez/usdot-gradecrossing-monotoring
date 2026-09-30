"""Per-cell occupancy timers (seconds) and region extraction.

The alarm is driven by *how long part of the zone has been occupied*, not by
how long one tracker ID survived. Blob splits/merges, ID switches and brief
occlusions therefore cannot reset the dwell clock: a cell keeps its timer
through up to ``grace_seconds`` of looking clear, and "uncertain" frames
(glare, failed alignment) simply pause it.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import OccupancyConfig


@dataclass
class Region:
    cells: np.ndarray            # bool (rows, cols)
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2 in working pixels
    dwell: float                 # seconds (median over the region's cells)
    max_dwell: float
    n_cells: int
    structural: bool             # includes texture/chroma evidence, not brightness only
    source: str = "occupancy"


class OccupancyTimers:
    def __init__(self, zone_cells: np.ndarray, cfg: OccupancyConfig):
        self.zone = zone_cells
        self.cfg = cfg
        self.occ = np.zeros(zone_cells.shape, np.float32)
        self.gap = np.zeros(zone_cells.shape, np.float32)
        self.structural = np.zeros(zone_cells.shape, bool)

    def update(self, changed: np.ndarray, uncertain: np.ndarray, structural: np.ndarray,
               dt: float, suppress: np.ndarray | None = None,
               moving: np.ndarray | None = None) -> None:
        """``moving`` cells are changed but not stable: they hold their timer
        (neither count nor reset) — traffic flowing over the crossing."""
        stable = changed if moving is None else changed & ~moving
        occupied = stable & self.zone
        clear = ~changed & ~uncertain & self.zone

        self.occ[occupied] += dt
        self.gap[occupied] = 0.0
        self.structural |= structural & occupied

        self.gap[clear] += dt
        expired = clear & (self.gap > self.cfg.grace_seconds)
        self.reset(expired)

        if suppress is not None:
            self.reset(suppress)

    def reset(self, mask: np.ndarray | None = None) -> None:
        if mask is None:
            mask = np.ones(self.occ.shape, bool)
        self.occ[mask] = 0.0
        self.gap[mask] = 0.0
        self.structural[mask] = False

    @property
    def active(self) -> np.ndarray:
        """Cells currently carrying a timer (occupied, possibly in their grace period)."""
        return self.occ > 0

    def regions(self, min_seconds: float, cell_size: int) -> list[Region]:
        grid = ((self.occ >= min_seconds) & self.zone).astype(np.uint8)
        if not grid.any():
            return []
        # Close 1-cell gaps so one object is one region.
        padded = cv2.copyMakeBorder(grid, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        closed = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))[1:-1, 1:-1]
        grid = closed & self.zone.astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(grid, connectivity=8)
        out = []
        for label in range(1, n):
            cells = labels == label
            timed = cells & (self.occ >= min_seconds)
            if timed.sum() < self.cfg.min_region_cells:
                continue
            x, y, w, h = (int(v) for v in stats[label, :4])
            vals = self.occ[timed]
            out.append(Region(
                cells=cells,
                bbox=(x * cell_size, y * cell_size, (x + w) * cell_size, (y + h) * cell_size),
                dwell=float(np.median(vals)),
                max_dwell=float(vals.max()),
                n_cells=int(timed.sum()),
                structural=bool(self.structural[cells].any()),
            ))
        return out
