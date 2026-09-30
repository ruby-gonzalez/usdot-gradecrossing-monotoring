"""Optional object detector + tracker (Ultralytics YOLO with ByteTrack/BoT-SORT).

The detector never decides *whether* something is on the crossing — the cell
occupancy path does, for any object, known class or not. The detector is used
to:

1. **label** occupied regions (vehicle / person / animal / unknown),
2. recognise a **train**, which is supposed to occupy the crossing, and
3. keep **moving traffic** out of the reference update, and
4. provide a second, independent alarm path: a tracked vehicle, person or
   animal that stays still inside the zone (``TrackDwell``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .config import DetectorConfig
from .zone import Zone

GROUPS = {
    "vehicle": {"car", "truck", "bus", "motorcycle", "van", "pickup", "suv", "vehicle", "trailer"},
    "person": {"person", "pedestrian", "bicycle", "cyclist", "bike"},
    "animal": {"dog", "horse", "sheep", "cow", "bear", "cat", "bird", "deer", "elephant",
               "zebra", "giraffe", "animal"},
    "train": {"train", "locomotive", "railcar", "tram"},
    "gate": {"crossing_gate", "gate_arm", "gate_mast", "boom_barrier", "barrier"},
}
TRACKABLE = {"vehicle", "person", "animal"}


def normalize(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


def group_of(name: str) -> str:
    norm = normalize(name)
    for group, names in GROUPS.items():
        if norm in names:
            return group
    return "other"


@dataclass
class Detection:
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 (working / anchor coords)
    name: str
    group: str
    confidence: float
    track_id: int | None = None

    @property
    def center(self) -> tuple[float, float]:
        return (self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2


class YoloDetector:
    def __init__(self, cfg: DetectorConfig):
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ImportError("Detector requested but ultralytics is not installed "
                              "(pip install ultralytics)") from exc
        self.cfg = cfg
        self.model = YOLO(cfg.weights)
        names = self.model.names
        self.names = names if isinstance(names, dict) else dict(enumerate(names))
        # Only run classes we have a use for; unknown objects are the occupancy path's job.
        self.classes = [i for i, n in self.names.items() if group_of(n) != "other"] or None

    def __call__(self, frame_bgr: np.ndarray) -> list[Detection]:
        cfg = self.cfg
        kwargs = dict(conf=cfg.confidence, imgsz=cfg.imgsz, verbose=False, classes=self.classes)
        if cfg.device:
            kwargs["device"] = cfg.device
        if cfg.tracker:
            results = self.model.track(frame_bgr, persist=True, tracker=cfg.tracker, **kwargs)
        else:
            results = self.model.predict(frame_bgr, **kwargs)
        out: list[Detection] = []
        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                continue
            xyxy = r.boxes.xyxy.cpu().numpy()
            cls = r.boxes.cls.cpu().numpy().astype(int)
            conf = r.boxes.conf.cpu().numpy()
            ids = r.boxes.id.cpu().numpy().astype(int) if r.boxes.id is not None else [None] * len(cls)
            for box, c, p, tid in zip(xyxy, cls, conf, ids):
                name = self.names.get(int(c), str(c))
                out.append(Detection(tuple(float(v) for v in box), name, group_of(name), float(p),
                                     None if tid is None else int(tid)))
        return out


def train_present(detections: list[Detection], zone: Zone, cfg: DetectorConfig) -> bool:
    return any(d.group == "train" and zone.box_covers_zone(d.box) >= cfg.train_zone_fraction
               for d in detections)


@dataclass
class TrackCandidate:
    track_id: int
    group: str
    box: tuple[float, float, float, float]
    dwell: float


class TrackDwell:
    """Seconds each tracked road user has continuously been inside the zone
    (foot point in the zone and ``track_zone_overlap`` of its box). With
    ``track_require_stationary`` only time standing still (center within
    ``track_stationary_px`` of where the stop began) counts.
    """

    def __init__(self, cfg: DetectorConfig, forget_seconds: float = 2.0):
        self.cfg = cfg
        self.forget = forget_seconds
        self.state: dict[int, dict] = {}

    def update(self, detections: list[Detection], zone: Zone, t: float, fresh: bool,
               changed_cells: np.ndarray | None = None) -> list[TrackCandidate]:
        """``changed_cells``: cells that currently differ from the empty
        reference (or carry an occupancy timer). A track only counts while the
        cells under it are corroborated as changed — a car parked in the
        background, present in the reference, is scenery, not an obstruction.
        """
        cfg = self.cfg
        h, w = zone.mask.shape
        if fresh:
            for d in detections:
                if d.track_id is None or d.group not in TRACKABLE:
                    continue
                fx = int(np.clip((d.box[0] + d.box[2]) / 2, 0, w - 1))
                fy = int(np.clip(d.box[3], 0, h - 1))
                inside = bool(zone.mask[fy, fx]) and zone.box_zone_overlap(d.box) >= cfg.track_zone_overlap
                st = self.state.get(d.track_id)
                if not inside:
                    self.state.pop(d.track_id, None)
                    continue
                cx, cy = d.center
                moved = st is not None and np.hypot(cx - st["anchor"][0], cy - st["anchor"][1]) > cfg.track_stationary_px
                if st is None or (cfg.track_require_stationary and moved):
                    st = {"anchor": (cx, cy), "since": t, "group": d.group, "corroborated": -1e9}
                if changed_cells is not None:
                    under = zone.box_to_cells(d.box) & zone.cell_mask
                    if under.any() and (changed_cells & under).sum() >= cfg.track_corroboration * under.sum():
                        st["corroborated"] = t
                else:
                    st["corroborated"] = t
                st.update(last=t, box=d.box)
                self.state[d.track_id] = st
        for tid in [k for k, v in self.state.items() if t - v["last"] > self.forget]:
            del self.state[tid]
        return [TrackCandidate(tid, v["group"], v["box"], t - v["since"])
                for tid, v in self.state.items()
                if t - v["corroborated"] <= cfg.track_corroboration_seconds]
