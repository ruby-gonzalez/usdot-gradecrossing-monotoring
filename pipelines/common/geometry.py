"""Danger zone, vehicle footprints and ID-free stationarity (shared by the YOLO pipelines).

A *stop* is a detector box that keeps re-appearing at the same place (IoU >= 0.5 with where it
was first seen, gaps <= 1 s) for >= 3 s, whatever track IDs a tracker would give it. Its
*footprint* is the bottom quarter of its median box. Relative to the rail band (the zone
polygon):
  on     footprint overlaps the band (>= 5 % of the footprint)
  close  footprint within `close` box-heights of the band ("stopped too close")
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Zone:
    mask: np.ndarray        # uint8 {0,255}, video resolution
    dist: np.ndarray        # float32: px to the zone (0 inside)

    @classmethod
    def load(cls, path: str | Path, size: tuple[int, int]) -> "Zone":
        """Polygon JSON (Nx2 list or {"vertices": ...}) in the video's own pixel coordinates."""
        data = json.loads(Path(path).read_text())
        if isinstance(data, dict):
            data = data.get("vertices") or data.get("polygon") or data.get("points")
        w, h = size
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [np.round(np.asarray(data, np.float32)).astype(np.int32)], 255)
        return cls(mask, cv2.distanceTransform(255 - mask, cv2.DIST_L2, 5))

    def relation(self, box) -> tuple[float, float]:
        """(footprint overlap with the zone, footprint distance to it in box heights)."""
        h, w = self.mask.shape
        x1, y1, x2, y2 = box
        bh = max(1.0, float(y2 - y1))
        fy1 = int(np.clip(y2 - 0.25 * bh, 0, h - 1)); fy2 = int(np.clip(y2, fy1 + 1, h))
        fx1 = int(np.clip(x1, 0, w - 1)); fx2 = int(np.clip(x2, fx1 + 1, w))
        foot = self.mask[fy1:fy2, fx1:fx2]
        return float((foot > 0).mean()), float(self.dist[fy1:fy2, fx1:fx2].min()) / bh


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return inter / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


@dataclass
class _Cluster:
    anchor: np.ndarray
    start: float
    last: float
    boxes: list = field(default_factory=list)
    times: list = field(default_factory=list)


class StationaryClusters:
    """Online, track-ID-free grouping of detections into 'something stands here' clusters."""

    def __init__(self, min_iou: float = 0.5, max_gap: float = 1.0, ignore=("person",)):
        self.min_iou, self.max_gap, self.ignore = min_iou, max_gap, set(ignore)
        self.active: list[_Cluster] = []
        self.done: list[_Cluster] = []

    def update(self, t: float, boxes) -> None:
        still = []
        for c in self.active:
            (still if t - c.last <= self.max_gap else self.done).append(c)
        self.active = still
        for x1, y1, x2, y2, cls, *_ in boxes:
            if cls in self.ignore:
                continue
            b = np.array([x1, y1, x2, y2], np.float32)
            best, best_iou = None, self.min_iou
            for c in self.active:
                v = iou(c.anchor, b)
                if v >= best_iou:
                    best, best_iou = c, v
            if best is None:
                self.active.append(_Cluster(b, t, t, [b], [t]))
            else:
                best.last = t
                best.boxes.append(b)
                best.times.append(t)

    def finish(self) -> list[_Cluster]:
        self.done += self.active
        self.active = []
        return self.done


def stop_events(clusters, zone: Zone, stationary_s: float = 3.0, close: float | None = 0.75) -> list[dict]:
    """Clusters that stood still >= stationary_s on (or, if `close` is set, near) the rail band."""
    out = []
    for c in clusters:
        dur = c.last - c.start
        if dur < stationary_s:
            continue
        box = np.median(np.stack(c.boxes), axis=0)
        overlap, dist = zone.relation(box)
        kind = "on" if overlap >= 0.05 else ("close" if close is not None and dist <= close else None)
        if kind:
            out.append({"start": round(float(c.start), 2), "end": round(float(c.last), 2),
                        "alarm_at": round(float(c.start + stationary_s), 2), "kind": kind,
                        "stationary_s": round(float(dur), 2), "footprint_overlap": round(overlap, 3),
                        "footprint_dist_box_heights": round(dist, 3), "box": [round(float(v), 1) for v in box]})
    return sorted(out, key=lambda e: e["start"])


def merge_intervals(intervals, gap: float = 1.0) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1] + gap:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def overlaps(a0: float, a1: float, b0: float, b1: float, tol: float = 0.0) -> bool:
    return a0 <= b1 + tol and b0 <= a1 + tol


@dataclass
class DrawnZones:
    """Hand-drawn zones (data/zones_v2 format): the rail zone, and the too-close areas next to it.

    E39 rule: on the tracks if >= 5 % of the footprint is in the rail zone; too close if >= `area_share` of the footprint
    is in a too-close area. The area (rail zone + too-close areas) is also the Track 2 area.
    E42 option `far_share`: a lower threshold when the footprint touches a too-close area beyond the tracks (seen from the
    camera; its centre is higher in the picture than the rail zone's), where cars stand far away and overlap thin strips."""
    rail: np.ndarray        # uint8 {0,255}
    close: np.ndarray       # uint8 {0,255}, too-close areas
    area_share: float = 0.10
    far: np.ndarray | None = None       # uint8 {0,255}, the too-close areas beyond the tracks
    far_share: float | None = None

    @classmethod
    def load(cls, path: str | Path, size: tuple[int, int], area_share: float = 0.10,
             far_share: float | None = None) -> "DrawnZones":
        z = json.loads(Path(path).read_text())
        w, h = size
        rail = np.zeros((h, w), np.uint8); close = np.zeros((h, w), np.uint8); far = np.zeros((h, w), np.uint8)
        # Accept both zones_v2 format {"rail": ..., "approach": ...} and the older
        # single-polygon format {"vertices": ...} (experiments/railwayvids/zones/).
        # In the old format there are no too-close areas, so Track 2 only flags the rail zone.
        if "rail" in z:
            rail_pts = z["rail"]
            approach = z.get("approach", [])
        elif "vertices" in z:
            rail_pts = z["vertices"]
            approach = []
        else:
            raise KeyError(f"Zone file {path} has neither 'rail' nor 'vertices' key; keys found: {list(z.keys())}")
        cv2.fillPoly(rail, [np.round(np.asarray(rail_pts, np.float32)).astype(np.int32)], 255)
        ry = float(np.mean(np.asarray(rail_pts, np.float32)[:, 1]))
        for q in approach:
            q = np.round(np.asarray(q, np.float32)).astype(np.int32)
            cv2.fillPoly(close, [q], 255)
            if q[:, 1].mean() < ry:
                cv2.fillPoly(far, [q], 255)
        return cls(rail, close, area_share, far, far_share)

    @property
    def area(self) -> np.ndarray:
        return np.maximum(self.rail, self.close)

    def footprint(self, box, frac: float = 0.25):
        h, w = self.rail.shape
        x1, y1, x2, y2 = box[:4]
        bh = max(1.0, float(y2 - y1))
        fy1 = int(np.clip(y2 - frac * bh, 0, h - 1)); fy2 = int(np.clip(y2, fy1 + 1, h))
        fx1 = int(np.clip(x1, 0, w - 1)); fx2 = int(np.clip(x2, fx1 + 1, w))
        return slice(fy1, fy2), slice(fx1, fx2)

    def kind(self, box) -> tuple[str | None, float, float]:
        """('on' / 'close' / None, share of the footprint in the rail zone, share in a too-close area)"""
        sy, sx = self.footprint(box)
        on = float((self.rail[sy, sx] > 0).mean()); cl = float((self.close[sy, sx] > 0).mean())
        thr = self.far_share if self.far_share is not None and self.far is not None and (self.far[sy, sx] > 0).any() else self.area_share
        return ("on" if on >= 0.05 else "close" if cl >= thr else None), on, cl

    def occupied(self, boxes) -> bool:
        """Track 2: some box (any class) has >= 5 % of its bottom quarter in the area"""
        a = self.area
        for b in boxes:
            sy, sx = self.footprint(b)
            if (a[sy, sx] > 0).mean() >= 0.05:
                return True
        return False


def drawn_stop_events(clusters, zones: DrawnZones, stationary_s: float = 3.0) -> list[dict]:
    """E8 stops judged with the drawn zones (E39 baseline)."""
    out = []
    for c in clusters:
        dur = c.last - c.start
        if dur < stationary_s:
            continue
        box = np.median(np.stack(c.boxes), axis=0)
        kind, on, cl = zones.kind(box)
        if kind:
            out.append({"start": round(float(c.start), 2), "end": round(float(c.last), 2),
                        "alarm_at": round(float(c.start + stationary_s), 2), "kind": kind, "rule": "stop", "stationary_s": round(float(dur), 2),
                        "share_rail": round(on, 3), "share_close": round(cl, 3), "box": [round(float(v), 1) for v in box]})
    return sorted(out, key=lambda e: e["start"])


def dwell_events(frames, zones: DrawnZones, min_s: float = 5.0, min_iou: float = 0.3, max_gap: float = 1.0) -> list[dict]:
    """E42 dwell rule: a vehicle followed frame to frame (IoU >= min_iou with its last box, gaps <= max_gap) whose footprint
    stays >= 5 % in the rail zone for >= min_s, moving or not (slow / creeping vehicles never stand still for 3 s)."""
    active, done = [], []
    for f in frames:
        t = f["t"]
        done += [tr for tr in active if t - tr["t"][-1] > max_gap]; active = [tr for tr in active if t - tr["t"][-1] <= max_gap]
        used = set()
        for b in f["boxes"]:
            if b[4] == "person":
                continue
            bb = np.array(b[:4], np.float32); best, bi = None, min_iou
            for tr in active:
                if id(tr) not in used:
                    v = iou(tr["box"][-1], bb)
                    if v >= bi:
                        best, bi = tr, v
            if best is None:
                best = {"t": [], "box": [], "on": []}; active.append(best)
            used.add(id(best)); sy, sx = zones.footprint(bb)
            best["t"].append(t); best["box"].append(bb); best["on"].append(float((zones.rail[sy, sx] > 0).mean()))
    out = []
    for tr in done + active:
        t, on = np.array(tr["t"]), np.array(tr["on"]) >= 0.05; i = 0
        while i < len(t):
            if not on[i]:
                i += 1; continue
            j = i
            while j + 1 < len(t) and on[j + 1] and t[j + 1] - t[j] <= max_gap:
                j += 1
            if t[j] - t[i] >= min_s:
                box = np.median(np.stack(tr["box"][i:j + 1]), axis=0)
                out.append({"start": round(float(t[i]), 2), "end": round(float(t[j]), 2), "alarm_at": round(float(t[i] + min_s), 2),
                            "kind": "on", "rule": "dwell", "stationary_s": round(float(t[j] - t[i]), 2),
                            "share_rail": round(float(np.median(tr["on"][i:j + 1])), 3), "share_close": 0.0,
                            "box": [round(float(v), 1) for v in box]})
            i = j + 1
    return sorted(out, key=lambda e: e["start"])


def alert_intervals(times, flags, min_s: float = 3.0, gap_s: float = 2.0) -> list[tuple[float, float]]:
    """Track 2: occupied stretches (gaps <= gap_s bridged) lasting >= min_s"""
    runs, s0, last = [], None, None
    for t, f in zip(times, flags):
        if f:
            if s0 is None or t - last > gap_s:
                if s0 is not None:
                    runs.append((s0, last))
                s0 = t
            last = t
    if s0 is not None:
        runs.append((s0, last))
    return [(a, b) for a, b in runs if b - a >= min_s]
