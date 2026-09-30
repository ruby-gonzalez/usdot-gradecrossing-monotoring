"""End-to-end behaviour on synthetic scenes with exact ground truth."""

import numpy as np
import pytest

from crossing_monitor import CrossingMonitor, MonitorConfig
from crossing_monitor.synth import scenario


def run(name, fps=10.0, with_reference=True, cfg=None):
    sc = scenario(name, fps)
    records = []
    refs = [sc.empty_reference()] if with_reference else None
    mon = CrossingMonitor(cfg or MonitorConfig(), sc.zone, (640, 360), refs, event_sink=records.append)
    statuses = []
    t = 0.0
    for t, frame in sc.frames():
        statuses.append((t, mon.process(frame, t).status))
    mon.finish(t)
    alarms = [r for r in records if r["type"] == "alarm"]
    return sc, statuses, alarms, records


def first(statuses, status):
    return next((t for t, s in statuses if s == status), None)


@pytest.mark.parametrize("name", ["empty", "pass_through", "traffic_stream", "lighting", "shadow"])
def test_no_alarm_without_obstruction(name):
    _, statuses, alarms, _ = run(name)
    assert alarms == []
    assert {s for _, s in statuses} <= {"CLEAR"}, f"unexpected states in {name}"


def test_stopped_car_alarms_after_dwell_and_clears():
    sc, statuses, alarms, records = run("stopped_car")
    assert len(alarms) == 1
    stop = 3.0   # car is fully on the rails by ~3 s
    alarm_t = alarms[0]["t"]
    cfg = MonitorConfig()
    assert stop + cfg.occupancy.alarm_seconds - 1.0 <= alarm_t <= stop + cfg.occupancy.alarm_seconds + 1.5
    ends = [r for r in records if r["type"] == "event_end"]
    assert ends and ends[-1]["end_reason"] == "cleared"
    assert 25.0 < ends[-1]["t"] < 30.0                    # leaves at 25 s
    assert statuses[-1][1] == "CLEAR"


def test_threshold_is_in_seconds_not_frames():
    """Same scene at 5 and 20 fps must alarm at the same time."""
    t5 = run("stopped_car", fps=5.0)[2][0]["t"]
    t20 = run("stopped_car", fps=20.0)[2][0]["t"]
    assert abs(t5 - t20) <= 0.5


def test_unknown_small_object_alarms():
    _, _, alarms, _ = run("debris")
    assert len(alarms) == 1
    assert alarms[0]["label"] == "unknown"
    assert 14.0 <= alarms[0]["t"] <= 16.5                  # appears at 5 s


def test_camera_shake_does_not_break_detection():
    _, statuses, alarms, _ = run("jitter_stop")
    assert len(alarms) == 1
    assert first(statuses, "DEGRADED") is None


@pytest.mark.slow
def test_long_stop_is_not_absorbed():
    """The failure mode of adaptive background subtraction: a car stopped for
    10 minutes must stay in ALARM for the whole time."""
    _, statuses, alarms, records = run("long_stop", fps=2.0)
    assert len(alarms) == 1
    alarm_t = alarms[0]["t"]
    during = [s for t, s in statuses if alarm_t <= t <= 604.0]
    assert during and all(s == "ALARM" for s in during)
    ends = [r for r in records if r["type"] == "event_end"]
    assert ends[-1]["dwell"] > 590


def test_bootstrap_without_reference():
    """No reference image: INITIALIZING during the median window, then normal
    operation; a car arriving after the window is detected."""
    cfg = MonitorConfig.load(overrides={"reference": {"bootstrap_seconds": 2.0}})
    _, statuses, alarms, _ = run("stopped_car", with_reference=False, cfg=cfg)
    assert statuses[0][1] == "INITIALIZING"
    assert first(statuses, "CLEAR") is not None and first(statuses, "CLEAR") >= 2.0
    assert len(alarms) == 1


def test_bootstrap_bakes_in_an_object_present_most_of_the_window():
    """Documented limitation: an object present for most of the bootstrap
    window becomes part of the reference. Deployments should load a
    verified-empty reference (``make-reference``) instead."""
    _, _, alarms, records = run("stopped_car", with_reference=False)   # 8 s window, car from ~2.3 s
    assert not any(r["t"] < 25.0 for r in alarms)


def test_alarm_seconds_config_respected():
    cfg = MonitorConfig.load(overrides={"occupancy": {"alarm_seconds": 5.0}})
    _, _, alarms, _ = run("stopped_car", cfg=cfg)
    assert 7.0 <= alarms[0]["t"] <= 9.5
