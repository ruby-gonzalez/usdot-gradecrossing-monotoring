"""Pipeline-level behaviour that needs a fake detector or a reference bank."""

import numpy as np

from crossing_monitor import CrossingMonitor, MonitorConfig
from crossing_monitor.detector import Detection
from crossing_monitor.synth import scenario


class FakeDetector:
    """Returns scripted detections: fn(t) -> list[Detection]."""

    def __init__(self, fn):
        self.fn = fn
        self.t = 0.0

    def __call__(self, frame):
        return self.fn(self.t)


def run(sc, detector=None, refs=None, cfg=None):
    records = []
    mon = CrossingMonitor(cfg or MonitorConfig(), sc.zone, (640, 360),
                          refs or [sc.empty_reference()], detector=detector, event_sink=records.append)
    statuses = []
    t = 0.0
    for t, frame in sc.frames():
        if detector is not None:
            detector.t = t
        statuses.append(mon.process(frame, t).status)
    mon.finish(t)
    return statuses, records


def test_train_pauses_obstruction_logic():
    """A 'train' covering the zone for 20 s must not raise an obstruction alarm."""
    sc = scenario("stopped_car")   # the stopped car stands in for the train body
    det = FakeDetector(lambda t: [Detection((0, 120, 640, 240), "train", "train", 0.9, 1)] if 2 <= t <= 26 else [])
    statuses, records = run(sc, det)
    assert not [r for r in records if r["type"] == "alarm"]
    assert "TRAIN" in statuses


def test_alarm_active_when_train_arrives_is_logged():
    sc = scenario("stopped_car")
    det = FakeDetector(lambda t: [Detection((0, 120, 640, 240), "train", "train", 0.9, 1)] if t >= 20 else [])
    _, records = run(sc, det)
    assert any(r["type"] == "alarm" for r in records)
    ends = [r for r in records if r["type"] == "event_end"]
    assert ends and ends[0]["end_reason"] == "train_arrived" and ends[0]["alarm_at"] is not None


def test_detected_occluder_in_front_of_zone_does_not_alarm():
    """A car waiting *in front of* the zone (feet below it) hides the zone in
    the image; with a detection explaining it, no alarm. Without a detector
    the same pixels alarm (the safe default for unknown objects)."""
    sc = scenario("stopped_car")
    # Pretend the car's box extends below the zone: feet at y=300, nearer the camera.
    box = (300, 145, 346, 300)
    det = FakeDetector(lambda t: [Detection(box, "car", "vehicle", 0.9, 5)] if 2 <= t <= 25 else [])
    _, records = run(sc, det)
    assert not [r for r in records if r["type"] == "alarm"]
    _, records_nodet = run(sc)
    assert [r for r in records_nodet if r["type"] == "alarm"]


def test_parked_car_in_reference_is_not_an_obstruction_for_track_path():
    """A stationary detected car that is part of the reference (e.g. parked in
    the background, overlapping the zone in the image) must not alarm through
    the detector-track path: nothing differs from the reference under it."""
    sc = scenario("empty")
    det = FakeDetector(lambda t: [Detection((100, 150, 160, 210), "car", "vehicle", 0.9, 3)])
    _, records = run(sc, det)
    assert not [r for r in records if r["type"] == "alarm"]


def test_reference_bank_picks_matching_reference():
    """Day + night references: a dark scene selects the dark one and stays clear."""
    sc = scenario("lighting")      # goes to 0.55x brightness from 10 s to 15 s
    day = sc.empty_reference()
    night = np.clip(day.astype(np.float32) * 0.5, 0, 255).astype(np.uint8)
    statuses, records = run(sc, refs=[day, night])
    assert not [r for r in records if r["type"] == "alarm"]
    assert set(statuses) <= {"CLEAR"}


def test_car_across_thin_zone_is_not_an_occluder():
    """Oblique view of a thin zone: the box bottom of a car parked across the
    rails lies below the band, but its footprint overlaps it. It must count as
    on the crossing (alarm), not as hiding it."""
    sc = scenario("stopped_car")       # car spans y 145..229, zone band 150..220
    box = (300, 145, 346, 240)         # box bottom below the band, footprint 216..240 overlaps it
    det = FakeDetector(lambda t: [Detection(box, "car", "vehicle", 0.9, 5)] if 2 <= t <= 25 else [])
    _, records = run(sc, det)
    assert [r for r in records if r["type"] == "alarm"]
