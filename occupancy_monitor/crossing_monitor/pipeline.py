"""CrossingMonitor: one call per frame, returns the crossing status.

Per frame:
  resize -> [bootstrap reference] -> align to reference anchor -> detector
  -> cell change vs reference -> occupancy timers -> regions -> events
  -> selective reference update

Status priority: INITIALIZING, then ALARM > TRAIN > DEGRADED > WARNING > CLEAR.
DEGRADED means the monitor currently cannot see the zone well enough
(alignment lost or most of the zone uncertain) and is reported rather than
silently treated as CLEAR.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .alignment import AlignResult, FrameAligner
from .change import CellChangeDetector, CellMotion, ChangeResult
from .config import MonitorConfig
from .detector import TRACKABLE, Detection, TrackCandidate, TrackDwell, YoloDetector, train_present
from .events import Event, EventManager
from .occupancy import OccupancyTimers, Region
from .reference import Bootstrapper, Reference, ReferenceBank
from .zone import Zone, working_size


@dataclass
class FrameResult:
    t: float
    status: str
    frame: np.ndarray                       # aligned working frame (what the monitor analysed)
    events: list[Event] = field(default_factory=list)
    regions: list[Region] = field(default_factory=list)
    change: ChangeResult | None = None
    align: AlignResult | None = None
    detections: list[Detection] = field(default_factory=list)
    tracks: list[TrackCandidate] = field(default_factory=list)
    train: bool = False
    degraded: bool = False
    occupancy: np.ndarray | None = None      # per-cell seconds
    moving: np.ndarray | None = None


class CrossingMonitor:
    def __init__(self, cfg: MonitorConfig, polygon_src: np.ndarray, source_size: tuple[int, int],
                 references: list[np.ndarray] | None = None, detector=None, event_sink=None):
        """
        Args:
            polygon_src: danger-zone polygon in source-video pixels.
            source_size: (width, height) of the incoming frames.
            references: optional list of verified-empty reference images (BGR,
                any size); several = day/night bank. None = bootstrap.
            detector: callable frame -> list[Detection]; None builds a
                YoloDetector if ``cfg.detector.weights`` is set.
        """
        self.cfg = cfg
        self.source_size = source_size
        self.work_size = working_size(*source_size, cfg.frame)
        self.zone = Zone.build(polygon_src, source_size, self.work_size, cfg.frame, cfg.zone)
        self.cells = CellChangeDetector(cfg.change, cfg.frame.cell_size)
        self.timers = OccupancyTimers(self.zone.cell_mask, cfg.occupancy)
        self.motion = CellMotion(cfg.frame.cell_size, cfg.occupancy.motion_lag_seconds,
                                 cfg.occupancy.motion_threshold, cfg.occupancy.motion_spread_cells)
        self.events = EventManager(cfg.occupancy, cfg.events, self.zone, event_sink)
        if detector is None and cfg.detector.weights:
            detector = YoloDetector(cfg.detector)
        self.detector = detector
        self.track_dwell = TrackDwell(cfg.detector)

        self.bank: ReferenceBank | None = None
        self.aligners: dict[int, FrameAligner] = {}
        self.bootstrapper: Bootstrapper | None = None
        if references:
            refs = [Reference.from_bgr(cv2.resize(r, self.work_size, interpolation=cv2.INTER_AREA), f"ref{i}")
                    for i, r in enumerate(references)]
            self.bank = ReferenceBank(refs)
        else:
            self.bootstrapper = Bootstrapper(cfg.reference, cfg.alignment, self.zone.mask)

        self._last_t: float | None = None
        self._last_detect_t = -1e9
        self._detections: list[Detection] = []
        self._train_seen = -1e9
        self._uncertain_since: float | None = None
        self._prev_clear: np.ndarray | None = None

    # ------------------------------------------------------------------ utils
    def _aligner(self) -> FrameAligner:
        idx = self.bank.active
        if idx not in self.aligners:
            self.aligners[idx] = FrameAligner(self.bank.current.anchor_gray, self.cfg.alignment, self.zone.mask)
        return self.aligners[idx]

    @property
    def reference(self) -> Reference | None:
        return None if self.bank is None else self.bank.current

    # ------------------------------------------------------------------ main
    def process(self, frame_bgr: np.ndarray, t: float) -> FrameResult:
        cfg = self.cfg
        dt = 0.0 if self._last_t is None else max(0.0, t - self._last_t)
        self._last_t = t
        work = cv2.resize(frame_bgr, self.work_size, interpolation=cv2.INTER_AREA)

        if self.bank is None:
            ref = self.bootstrapper.add(work, t)
            if ref is None:
                return FrameResult(t, "INITIALIZING", work)
            self.bank = ReferenceBank([ref])
            self.bootstrapper = None

        if self.bank.maybe_select(work, t, cfg.reference.bank_select_interval):
            # Keep the occupancy timers: resetting them would silently clear an
            # active alarm (a stopped car is still stopped under the new reference).
            self.motion.reset()

        aligner = self._aligner()
        align = aligner.estimate(cv2.cvtColor(work, cv2.COLOR_BGR2GRAY), t)
        aligned = aligner.warp(work, align)
        moving = self.motion.compute(aligned, t)

        fresh = False
        if self.detector is not None and t - self._last_detect_t >= cfg.detector.every_seconds:
            self._detections = self.detector(aligned)
            self._last_detect_t = t
            fresh = True
        detections = self._detections

        if train_present(detections, self.zone, cfg.detector):
            self._train_seen = t
        train = t - self._train_seen <= cfg.detector.train_hold_seconds

        ref = self.bank.current
        change = self.cells.compute(aligned, ref.bgr_u8(), ref.version,
                                    gain_mask=self._prev_clear)
        if not align.ok:
            # Cannot compare pixels we could not register: pause, don't guess.
            change.changed[:] = False
            change.structural[:] = False
            change.uncertain[:] = True

        occluded = self._occluded_cells(detections)
        if occluded.any():
            # A road user standing *in front of* the zone hides it in the image.
            # Those cells are not occupied — they are unobservable: pause them.
            change.changed &= ~occluded
            change.structural &= ~occluded
            change.uncertain |= occluded & self.zone.cell_mask

        zone_cells = self.zone.cell_mask
        uncertain_share = float((change.uncertain & zone_cells).sum()) / max(1, zone_cells.sum())
        if uncertain_share >= cfg.occupancy.degraded_uncertain_fraction:
            self._uncertain_since = t if self._uncertain_since is None else self._uncertain_since
        else:
            self._uncertain_since = None
        degraded = self._uncertain_since is not None and t - self._uncertain_since >= 1.0

        if train:
            # The train is supposed to occupy the crossing. Stop timing, and end
            # open events: an alarm that was active when the train arrived is
            # recorded with that reason in the log.
            if self.events.active:
                self.events.end_all(t, "train_arrived")
            self.timers.reset()
            regions, tracks = [], []
        else:
            self.timers.update(change.changed, change.uncertain, change.structural, dt, moving=moving)
            regions = self.timers.regions(cfg.occupancy.warning_seconds, cfg.frame.cell_size)
            tracks = (self.track_dwell.update(detections, self.zone, t, fresh,
                                              change.changed | self.timers.active)
                      if cfg.detector.track_dwell_enabled else [])
            self.events.update(t, regions, tracks, detections)

        self._update_reference(aligned, change, detections, align, train, dt)
        self._prev_clear = change.clear & ~self.timers.active

        status = self._status(train, degraded)
        return FrameResult(t, status, aligned, list(self.events.active), regions, change, align,
                           detections, tracks, train, degraded, self.timers.occ.copy(), moving)

    def _occluded_cells(self, detections: list[Detection]) -> np.ndarray:
        """Cells hidden by detected road users whose ground contact is nearer
        the camera than the zone (the image-bottom side, for a pole camera).

        Only *detected* road users are used: an unknown object in front of the
        zone cannot be told apart from one on it in 2D, and a false alarm is
        the safer error.
        """
        out = np.zeros(self.zone.shape, bool)
        mask = self.zone.mask
        h, w = mask.shape
        for d in detections:
            if d.group not in TRACKABLE:
                continue
            if self.zone.footprint_overlap(d.box) >= self.cfg.detector.footprint_zone_overlap:
                continue                       # standing in the zone: not an occluder
            x1 = int(np.clip(d.box[0], 0, w - 1)); x2 = int(np.clip(d.box[2], x1 + 1, w))
            fy = int(np.clip(d.box[3], 0, h - 1))
            if not mask[:fy, x1:x2].any():
                continue                       # zone is not behind it
            out |= self.zone.box_to_cells(d.box, touch=True)
        return out

    def _update_reference(self, aligned, change: ChangeResult, detections, align, train, dt) -> None:
        if train or not align.ok:
            return
        cs = self.cfg.frame.cell_size
        allowed = change.clear & ~self.timers.active
        m = self.cfg.reference.detection_margin_px
        for d in detections:
            x1, y1, x2, y2 = d.box
            allowed &= ~self.zone.box_to_cells((x1 - m, y1 - m, x2 + m, y2 + m))
        for ev in self.events.active:
            allowed &= ~ev.cells
        self.bank.current.update(aligned, allowed, cs, dt, self.cfg.reference)

    def _status(self, train: bool, degraded: bool) -> str:
        states = {ev.state for ev in self.events.active}
        if "alarm" in states:
            return "ALARM"
        if train:
            return "TRAIN"
        if degraded:
            return "DEGRADED"
        if "warning" in states:
            return "WARNING"
        return "CLEAR"

    def finish(self, t: float) -> None:
        self.events.end_all(t, "stream_end")
