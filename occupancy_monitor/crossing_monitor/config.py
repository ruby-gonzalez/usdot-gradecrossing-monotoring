"""Configuration for the crossing occupancy monitor.

Every time value is in **seconds** (never frames), so the same config behaves
the same at 10, 15 or 30 fps. Image-space values refer to the *working*
resolution (``frame.working_width``), not the source video.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class FrameConfig:
    working_width: int = 640      # frames are resized to this width before processing
    cell_size: int = 16           # side of one occupancy cell, working pixels


@dataclass
class ZoneConfig:
    # Safety margin added around the rail corridor polygon, as a fraction of
    # the corridor's short side (minAreaRect). A train is wider than the rails
    # and a car body overhangs its wheels, so the rails alone under-cover the
    # danger zone. Set to 0 when the polygon already is the danger zone.
    margin_fraction: float = 0.15
    margin_px: int | None = None  # absolute override (working px)
    min_cell_fraction: float = 0.3  # a cell belongs to the zone if >= this much of it is inside


@dataclass
class AlignmentConfig:
    enabled: bool = True
    max_corners: int = 300
    quality_level: float = 0.01
    min_distance: int = 12
    min_points: int = 20          # tracked + consistent points needed to trust an estimate
    fb_max_error: float = 1.5     # forward/backward LK consistency (px)
    ransac_threshold: float = 2.0
    min_inlier_ratio: float = 0.5
    max_translation_fraction: float = 0.15  # of frame width
    max_rotation_rad: float = 0.15
    deadzone_px: float = 0.4      # below this motion the frame is left unwarped
    exclude_zone_features: bool = True  # prefer static scenery outside the zone as anchors
    hold_seconds: float = 2.0     # after a failed estimate keep the last good one this long, then DEGRADED


@dataclass
class ChangeConfig:
    pre_blur: int = 3              # Gaussian kernel applied to both images (0 = off); tames noise/sub-px shift
    texture_std: float = 5.0       # cell gray std (0-255) below which a cell is "flat"
    ncc_changed: float = 0.40      # textured cells: NCC below => candidate change
    ncc_clear: float = 0.60        # textured cells: NCC above => clear
    # Ratio roughness: high-pass of log(current / reference). A shadow or
    # lighting change makes the ratio smooth; an object makes it rough.
    log_offset: float = 10.0       # log(x + offset) keeps dark pixels from exploding
    rough_window: int = 5          # box filter size of the high-pass
    rough_percentile: float = 70.0  # per-cell statistic: object must cover ~30% of the cell
    rough_abs: float = 0.035       # absolute roughness threshold (log units)
    rough_rel: float = 0.5         # ...and relative to the reference's own roughness
    flat_log_ratio: float = 0.45   # |log brightness ratio| above => brightness-only change (~x1.57)
    chroma: float = 4.0            # normalised-rg chromaticity distance (x100) above => colour change
    chroma_min_intensity: float = 40.0  # chromaticity is unreliable below this gray level
    dark_level: int = 8            # pixel gray <= this is "black" (under-exposed)
    glare_level: int = 247         # pixel gray >= this is "blown out" (glare, headlights)
    blinded_fraction: float = 0.5  # cells with this share of black/blown pixels are uncertain


@dataclass
class ReferenceConfig:
    bootstrap_seconds: float = 8.0     # temporal-median window when no reference image is given
    bootstrap_interval: float = 0.25   # sample spacing inside that window
    update_time_constant: float = 60.0  # seconds; selective update of clear cells only
    detection_margin_px: int = 8       # grow detection boxes before excluding them from updates
    bank_select_interval: float = 5.0  # how often to re-pick the best reference from the bank


@dataclass
class OccupancyConfig:
    grace_seconds: float = 1.0      # a cell may look clear this long without losing its timer
    warning_seconds: float = 3.0    # region dwell that opens a WARNING event
    alarm_seconds: float = 10.0     # region dwell that escalates the event to ALARM
    min_region_cells: int = 2
    # Stability gate (the "short-term background" of dual-background methods):
    # a cell only accumulates dwell while its content is also stable, i.e.
    # similar to how it looked ``motion_lag_seconds`` ago. A stream of cars
    # crossing keeps a cell "changed" but never stable, so it cannot add up to
    # an alarm; a stopped car (or a queue standing on the tracks) does.
    motion_lag_seconds: float = 1.0
    motion_threshold: float = 6.0   # per-cell mean |gray difference| over the lag
    motion_spread_cells: int = 1    # moving also marks neighbours (flat car panels hide motion)

    require_structure: bool = True  # region must include a texture/chroma change (not brightness only)
    degraded_uncertain_fraction: float = 0.5  # zone share of uncertain cells that flags DEGRADED


@dataclass
class EventConfig:
    clear_seconds: float = 2.0      # region gone this long => event ends
    match_iou: float = 0.1          # region <-> event association (cell masks)
    label_min_votes: int = 2


@dataclass
class DetectorConfig:
    weights: str | None = None      # e.g. yolo11n.pt or a fine-tuned crossing model; None = off
    confidence: float = 0.3
    imgsz: int = 640
    device: str | None = None
    tracker: str | None = "bytetrack.yaml"  # ultralytics tracker config, None = detect only
    every_seconds: float = 0.2      # run the detector at most this often
    # Train handling: a detected train covering the zone pauses the obstruction
    # logic (a train is supposed to occupy the crossing).
    train_zone_fraction: float = 0.15   # train box must cover this share of the zone...
    train_hold_seconds: float = 3.0     # ...and is assumed present this long after last seen
    # Second, independent alarm path: a detector track that sits still inside
    # the zone. Complements the cell occupancy path for low-contrast vehicles.
    track_dwell_enabled: bool = True
    # False: dwell = time the tracked road user has continuously been inside the
    # zone, moving or not (a car manoeuvring on the crossing is an obstruction;
    # passing traffic leaves within seconds under its own track ID).
    # True: only time spent standing still counts.
    track_require_stationary: bool = False
    track_stationary_px: float = 12.0   # box center may wander this much and still be "stopped"
    track_zone_overlap: float = 0.3     # share of the box inside the zone
    footprint_zone_overlap: float = 0.1  # share of the box's bottom quarter inside the zone = "standing in it"
    track_corroboration: float = 0.2    # share of the box's zone cells that must differ from the reference
    track_corroboration_seconds: float = 3.0  # ...at least once within this window


@dataclass
class MonitorConfig:
    frame: FrameConfig = field(default_factory=FrameConfig)
    zone: ZoneConfig = field(default_factory=ZoneConfig)
    alignment: AlignmentConfig = field(default_factory=AlignmentConfig)
    change: ChangeConfig = field(default_factory=ChangeConfig)
    reference: ReferenceConfig = field(default_factory=ReferenceConfig)
    occupancy: OccupancyConfig = field(default_factory=OccupancyConfig)
    events: EventConfig = field(default_factory=EventConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)

    @classmethod
    def load(cls, path: str | Path | None = None, overrides: dict | None = None) -> "MonitorConfig":
        data: dict = {}
        if path is not None:
            data = yaml.safe_load(Path(path).read_text()) or {}
        if overrides:
            data = _deep_merge(data, overrides)
        return _from_dict(cls, data)

    def to_dict(self) -> dict:
        return asdict(self)


def _deep_merge(base: dict, extra: dict) -> dict:
    out = dict(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _from_dict(cls, data: dict) -> Any:
    known = {f.name: f for f in fields(cls)}
    unknown = set(data) - set(known)
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} keys: {sorted(unknown)}")
    kwargs = {}
    for name, f in known.items():
        if name not in data:
            continue
        default = f.default_factory() if callable(f.default_factory) else f.default  # type: ignore[misc]
        value = data[name]
        kwargs[name] = _from_dict(type(default), value or {}) if is_dataclass(default) else value
    return cls(**kwargs)
