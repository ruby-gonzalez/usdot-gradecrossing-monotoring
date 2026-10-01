"""Danger-zone polygon, its safety margin, and the occupancy cell grid.

The polygon JSON format matches Gael's ``extract_roi.py`` / ``new_pipeline.py``
output (``track_corridor.json``): either a bare Nx2 list or a dict with
``vertices`` / ``polygon`` / ``points``, in *source video* pixel coordinates.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import FrameConfig, ZoneConfig


def load_polygon(path: str | Path) -> np.ndarray:
    data = json.loads(Path(path).read_text())
    if isinstance(data, dict):
        data = data.get("vertices") or data.get("polygon") or data.get("points")
    poly = np.asarray(data, dtype=np.float32)
    if poly.ndim != 2 or poly.shape[1] != 2 or len(poly) < 3:
        raise ValueError(f"{path}: expected an Nx2 polygon or a dict with vertices/polygon/points")
    return poly


def working_size(source_w: int, source_h: int, cfg: FrameConfig) -> tuple[int, int]:
    """Working (w, h): width fixed by config, both sides a multiple of the cell size."""
    cs = cfg.cell_size
    w = max(cs, int(round(cfg.working_width / cs)) * cs)
    h = max(cs, int(round(source_h * w / source_w / cs)) * cs)
    return w, h


@dataclass
class Zone:
    polygon: np.ndarray        # working coords, before margin
    mask: np.ndarray           # uint8 {0,255}, working size, margin included
    cell_mask: np.ndarray      # bool (rows, cols): cell belongs to the zone
    cell_size: int
    margin_px: int

    @property
    def shape(self) -> tuple[int, int]:
        return self.cell_mask.shape

    @property
    def area_px(self) -> int:
        return int(np.count_nonzero(self.mask))

    @classmethod
    def build(cls, polygon_src: np.ndarray, source_size: tuple[int, int],
              work_size: tuple[int, int], frame_cfg: FrameConfig, zone_cfg: ZoneConfig) -> "Zone":
        sw, sh = source_size
        ww, wh = work_size
        poly = polygon_src.astype(np.float32).copy()
        poly[:, 0] *= ww / sw
        poly[:, 1] *= wh / sh

        mask = np.zeros((wh, ww), np.uint8)
        cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 255)

        if zone_cfg.margin_px is not None:
            margin = int(zone_cfg.margin_px)
        else:
            (_, _), (rw, rh), _ = cv2.minAreaRect(poly)
            margin = int(round(zone_cfg.margin_fraction * min(rw, rh)))
        if margin > 0:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))
            mask = cv2.dilate(mask, kernel)

        cs = frame_cfg.cell_size
        rows, cols = wh // cs, ww // cs
        frac = (mask[: rows * cs, : cols * cs] > 0).reshape(rows, cs, cols, cs).mean(axis=(1, 3))
        cell_mask = frac >= zone_cfg.min_cell_fraction
        if not cell_mask.any():
            raise ValueError("Zone polygon covers no occupancy cells; check its coordinates")
        return cls(poly, mask, cell_mask, cs, margin)

    def box_zone_overlap(self, box: tuple[float, float, float, float]) -> float:
        """Share of an (x1, y1, x2, y2) box that lies inside the zone mask."""
        h, w = self.mask.shape
        x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
        x2, y2 = min(w, int(np.ceil(box[2]))), min(h, int(np.ceil(box[3])))
        if x2 <= x1 or y2 <= y1:
            return 0.0
        return float(np.count_nonzero(self.mask[y1:y2, x1:x2])) / float((x2 - x1) * (y2 - y1))

    def footprint_overlap(self, box: tuple[float, float, float, float], fraction: float = 0.25) -> float:
        """Share of the box's ground footprint (its bottom ``fraction``) inside the zone.

        A single bottom-centre foot point fails on oblique views of a thin
        zone: a car parked across the rails has its box bottom *below* the
        rail band. Its footprint strip still overlaps the band.
        """
        x1, y1, x2, y2 = box
        return self.box_zone_overlap((x1, y2 - fraction * (y2 - y1), x2, y2))

    def box_covers_zone(self, box: tuple[float, float, float, float]) -> float:
        """Share of the zone area covered by an (x1, y1, x2, y2) box."""
        h, w = self.mask.shape
        x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
        x2, y2 = min(w, int(np.ceil(box[2]))), min(h, int(np.ceil(box[3])))
        if x2 <= x1 or y2 <= y1:
            return 0.0
        return float(np.count_nonzero(self.mask[y1:y2, x1:x2])) / max(1, self.area_px)

    def box_to_cells(self, box: tuple[float, float, float, float], touch: bool = False) -> np.ndarray:
        """Bool cell grid for an (x1, y1, x2, y2) box: cells whose centers fall
        inside it, or (``touch=True``) every cell the box overlaps at all."""
        rows, cols = self.shape
        cs = self.cell_size
        if touch:
            x0, x1 = np.arange(cols) * cs, (np.arange(cols) + 1) * cs
            y0, y1 = np.arange(rows) * cs, (np.arange(rows) + 1) * cs
            in_x = (x1 > box[0]) & (x0 < box[2])
            in_y = (y1 > box[1]) & (y0 < box[3])
        else:
            centers_x = (np.arange(cols) + 0.5) * cs
            centers_y = (np.arange(rows) + 0.5) * cs
            in_x = (centers_x >= box[0]) & (centers_x <= box[2])
            in_y = (centers_y >= box[1]) & (centers_y <= box[3])
        return in_y[:, None] & in_x[None, :]
