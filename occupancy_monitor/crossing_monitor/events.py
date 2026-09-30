"""Obstruction events: WARNING -> ALARM -> ended, with labels and an audit log.

An event is opened when an occupied region (or a stationary detector track)
reaches ``warning_seconds`` of dwell, escalates to ALARM at ``alarm_seconds``,
and ends once its region has been gone for ``clear_seconds``. Every
transition is written to the event log so a reviewer can see exactly why an
alarm fired.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .config import EventConfig, OccupancyConfig
from .detector import Detection, TrackCandidate
from .occupancy import Region
from .zone import Zone


@dataclass
class Event:
    id: int
    started: float
    cells: np.ndarray
    bbox: tuple[int, int, int, int]
    state: str = "warning"          # warning | alarm | ended
    alarm_at: float | None = None
    last_seen: float = 0.0
    ended: float | None = None
    end_reason: str | None = None
    dwell: float = 0.0
    max_dwell: float = 0.0
    sources: set = field(default_factory=set)
    votes: Counter = field(default_factory=Counter)
    track_ids: set = field(default_factory=set)
    structural: bool = False

    def label(self, min_votes: int) -> str:
        if self.votes:
            group, n = self.votes.most_common(1)[0]
            if n >= min_votes:
                return group
        return "unknown"

    def record(self, kind: str, t: float, min_votes: int) -> dict:
        return {
            "type": kind, "t": round(t, 3), "event_id": self.id, "state": self.state,
            "label": self.label(min_votes), "started": round(self.started, 3),
            "alarm_at": None if self.alarm_at is None else round(self.alarm_at, 3),
            "ended": None if self.ended is None else round(self.ended, 3),
            "end_reason": self.end_reason, "dwell": round(self.dwell, 2),
            "max_dwell": round(self.max_dwell, 2), "bbox": list(self.bbox),
            "sources": sorted(self.sources), "track_ids": sorted(self.track_ids),
            "votes": dict(self.votes), "structural": self.structural,
        }


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    return float(inter) / float(max(1, np.logical_or(a, b).sum()))


def _box_overlap(det: tuple, box: tuple) -> float:
    """Share of the detection box inside ``box``."""
    x1, y1 = max(det[0], box[0]), max(det[1], box[1])
    x2, y2 = min(det[2], box[2]), min(det[3], box[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return inter / max(1e-6, (det[2] - det[0]) * (det[3] - det[1]))


class EventManager:
    def __init__(self, occ_cfg: OccupancyConfig, cfg: EventConfig, zone: Zone,
                 sink: Callable[[dict], None] | None = None):
        self.occ_cfg = occ_cfg
        self.cfg = cfg
        self.zone = zone
        self.sink = sink or (lambda rec: None)
        self.active: list[Event] = []
        self.history: list[Event] = []
        self._next_id = 1

    def _emit(self, kind: str, ev: Event, t: float) -> None:
        self.sink(ev.record(kind, t, self.cfg.label_min_votes))

    def end_all(self, t: float, reason: str) -> None:
        for ev in self.active:
            ev.state, ev.ended, ev.end_reason = "ended", t, reason
            self._emit("event_end", ev, t)
            self.history.append(ev)
        self.active = []

    def update(self, t: float, regions: list[Region], tracks: list[TrackCandidate],
               detections: list[Detection]) -> list[Event]:
        occ = self.occ_cfg
        candidates = list(regions)
        for tc in tracks:
            if tc.dwell >= occ.warning_seconds:
                cells = self.zone.box_to_cells(tc.box) & self.zone.cell_mask
                if cells.any():
                    candidates.append(Region(cells, tuple(int(v) for v in tc.box), tc.dwell, tc.dwell,
                                             int(cells.sum()), True, source=f"track:{tc.group}:{tc.track_id}"))

        matched: set[int] = set()
        for region in candidates:
            best, best_iou = None, self.cfg.match_iou
            for ev in self.active:
                iou = _mask_iou(region.cells, ev.cells)
                if iou >= best_iou:
                    best, best_iou = ev, iou
            if best is None:
                if occ.require_structure and not region.structural:
                    continue   # brightness-only change (e.g. a shadow): not an event yet
                best = Event(self._next_id, t, region.cells.copy(), region.bbox, last_seen=t)
                self._next_id += 1
                self.active.append(best)
                new = True
            else:
                new = False
            ev = best
            if ev.id in matched:
                # Second region of the same object this frame (e.g. split by a
                # low-contrast band, or occupancy + track): merge them.
                ev.cells = ev.cells | region.cells
                b = ev.bbox
                ev.bbox = (min(b[0], region.bbox[0]), min(b[1], region.bbox[1]),
                           max(b[2], region.bbox[2]), max(b[3], region.bbox[3]))
                ev.dwell = max(ev.dwell, region.dwell)
            else:
                ev.cells = region.cells.copy()
                ev.bbox = region.bbox
                # An alarmed event never counts down; a warning follows its region.
                ev.dwell = max(ev.dwell, region.dwell) if ev.state == "alarm" else region.dwell
            matched.add(ev.id)
            ev.last_seen = t
            ev.max_dwell = max(ev.max_dwell, region.max_dwell)
            ev.structural |= region.structural
            ev.sources.add(region.source.split(":")[0] if region.source.startswith("track") else region.source)
            if region.source.startswith("track"):
                _, group, tid = region.source.split(":")
                ev.votes[group] += 1
                ev.track_ids.add(int(tid))

            for det in detections:
                if det.group in ("train", "gate", "other"):
                    continue
                if _box_overlap(det.box, region.bbox) >= 0.5:
                    ev.votes[det.group] += 1
                    if det.track_id is not None:
                        ev.track_ids.add(det.track_id)

            if new:
                self._emit("event_start", ev, t)

            evidence_ok = ev.structural or not occ.require_structure or ev.label(self.cfg.label_min_votes) != "unknown"
            if ev.state == "warning" and region.dwell >= occ.alarm_seconds and evidence_ok:
                ev.state, ev.alarm_at = "alarm", t
                self._emit("alarm", ev, t)

        still = []
        for ev in self.active:
            if ev.id not in matched and t - ev.last_seen > self.cfg.clear_seconds:
                ev.state, ev.ended, ev.end_reason = "ended", t, "cleared"
                self._emit("event_end", ev, t)
                self.history.append(ev)
            else:
                still.append(ev)
        self.active = still
        return self.active


class JsonlSink:
    def __init__(self, path):
        self.f = open(path, "w")

    def __call__(self, rec: dict) -> None:
        self.f.write(json.dumps(rec) + "\n")
        self.f.flush()

    def close(self) -> None:
        self.f.close()
