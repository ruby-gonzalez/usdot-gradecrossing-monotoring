import json

import cv2
import numpy as np
import pytest

from crossing_monitor.change import CellChangeDetector
from crossing_monitor.config import MonitorConfig
from crossing_monitor.detector import Detection, TrackDwell, group_of
from crossing_monitor.evaluate import aggregate, score_video
from crossing_monitor.occupancy import OccupancyTimers
from crossing_monitor.zone import Zone, load_polygon, working_size

RNG = np.random.default_rng(0)


def textured(h=64, w=64, base=120, sigma=18):
    img = base + RNG.normal(0, sigma, (h, w, 1)) * np.ones((1, 1, 3))
    return np.clip(cv2.GaussianBlur(img.astype(np.float32), (3, 3), 0), 0, 255).astype(np.uint8)


# ----------------------------------------------------------------- config
def test_config_rejects_unknown_keys():
    with pytest.raises(ValueError):
        MonitorConfig.load(overrides={"occupancy": {"alarm_secs": 3}})


def test_config_yaml_roundtrip(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("occupancy:\n  alarm_seconds: 7\nframe:\n  cell_size: 8\n")
    cfg = MonitorConfig.load(p)
    assert cfg.occupancy.alarm_seconds == 7 and cfg.frame.cell_size == 8
    assert cfg.occupancy.warning_seconds == 3.0


# ------------------------------------------------------------------- zone
def test_zone_accepts_gael_format_and_scales(tmp_path):
    p = tmp_path / "track_corridor.json"
    p.write_text(json.dumps({"vertices": [[0, 300], [1280, 300], [1280, 440], [0, 440]], "source": "rail_model"}))
    poly = load_polygon(p)
    cfg = MonitorConfig()
    size = working_size(1280, 720, cfg.frame)
    assert size == (640, 368) or size == (640, 352) or size[0] == 640
    zone = Zone.build(poly, (1280, 720), size, cfg.frame, cfg.zone)
    ys = np.where(zone.mask.any(axis=1))[0]
    # 300..440 source -> ~150..220 working, plus a ~10 px margin.
    assert 135 <= ys.min() <= 152 and 218 <= ys.max() <= 235


def test_zone_margin_zero_keeps_polygon():
    cfg = MonitorConfig.load(overrides={"zone": {"margin_fraction": 0.0}})
    poly = np.array([[100, 100], [300, 100], [300, 200], [100, 200]], np.float32)
    zone = Zone.build(poly, (640, 360), (640, 352), cfg.frame, cfg.zone)
    assert zone.margin_px == 0
    assert abs(zone.area_px - 201 * 101) < 500


# ----------------------------------------------------------------- change
def test_change_ignores_global_gain_and_offset():
    ref = textured()
    cur = np.clip(ref.astype(np.float32) * 0.6 + 10, 0, 255).astype(np.uint8)
    res = CellChangeDetector(MonitorConfig().change, 16).compute(cur, ref, 0)
    assert not res.changed.any()


def test_change_ignores_smooth_shadow_inside():
    ref = textured(64, 64)
    shade = np.ones((64, 64), np.float32)
    shade[:, :] = np.linspace(0.5, 0.8, 64)[None, :]          # smooth illumination gradient
    cur = np.clip(ref * shade[..., None], 0, 255).astype(np.uint8)
    res = CellChangeDetector(MonitorConfig().change, 16).compute(cur, ref, 0)
    assert not res.structural.any()


def test_change_detects_object_over_texture():
    ref = textured()
    cur = ref.copy()
    cur[16:48, 16:48] = (40, 60, 200)                          # flat red box
    res = CellChangeDetector(MonitorConfig().change, 16).compute(cur, ref, 0)
    assert res.changed[1:3, 1:3].all() and res.structural[1:3, 1:3].all()
    assert not res.changed[0, 0]


def test_change_blinded_cells_are_uncertain():
    ref = textured()
    cur = ref.copy()
    cur[0:16, 0:16] = 255                                      # glare
    res = CellChangeDetector(MonitorConfig().change, 16).compute(cur, ref, 0)
    assert res.uncertain[0, 0] and not res.changed[0, 0]


# -------------------------------------------------------------- occupancy
def test_timers_grace_and_uncertain_hold():
    cfg = MonitorConfig().occupancy
    zone = np.ones((2, 2), bool)
    tm = OccupancyTimers(zone, cfg)
    on = np.array([[True, False], [False, False]])
    off = np.zeros((2, 2), bool)
    for _ in range(30):
        tm.update(on, off, on, 0.1)
    assert tm.occ[0, 0] == pytest.approx(3.0, abs=1e-4)
    for _ in range(5):                       # 0.5 s clear < 1 s grace: timer kept
        tm.update(off, off, off, 0.1)
    assert tm.occ[0, 0] == pytest.approx(3.0, abs=1e-4)
    for _ in range(50):                      # uncertain: paused, not reset
        tm.update(off, np.ones((2, 2), bool), off, 0.1)
    assert tm.occ[0, 0] == pytest.approx(3.0, abs=1e-4)
    for _ in range(11):                      # >1 s clear: reset
        tm.update(off, off, off, 0.1)
    assert tm.occ[0, 0] == 0.0


def test_regions_min_cells():
    cfg = MonitorConfig().occupancy
    tm = OccupancyTimers(np.ones((5, 5), bool), cfg)
    tm.occ[2, 2] = 5.0
    assert tm.regions(3.0, 16) == []
    tm.occ[2, 3] = 5.0
    (region,) = tm.regions(3.0, 16)
    assert region.n_cells == 2 and region.bbox == (32, 32, 64, 48)


# --------------------------------------------------------------- detector
def test_group_names():
    assert group_of("Car") == "vehicle" and group_of("crossing gate") == "gate"
    assert group_of("train") == "train" and group_of("umbrella") == "other"


def test_track_dwell_counts_time_in_zone_even_when_moving():
    cfg = MonitorConfig()
    poly = np.array([[0, 100], [640, 100], [640, 200], [0, 200]], np.float32)
    zone = Zone.build(poly, (640, 352), (640, 352), cfg.frame, cfg.zone)
    td = TrackDwell(cfg.detector)
    for i in range(50):                               # manoeuvring inside the zone for 5 s
        x = 200 + 4 * i
        c = td.update([Detection((x, 120, x + 60, 180), "car", "vehicle", 0.9, 7)], zone, i * 0.1, True)
    assert c[0].dwell == pytest.approx(4.9, abs=1e-6)
    c = td.update([Detection((300, 260, 360, 320), "car", "vehicle", 0.9, 7)], zone, 5.0, True)
    assert c == []                                    # left the zone


def test_track_dwell_resets_when_moving_if_stationary_required():
    cfg = MonitorConfig.load(overrides={"detector": {"track_require_stationary": True}})
    poly = np.array([[0, 100], [640, 100], [640, 200], [0, 200]], np.float32)
    zone = Zone.build(poly, (640, 352), (640, 352), cfg.frame, cfg.zone)
    td = TrackDwell(cfg.detector)
    for i in range(50):                               # stationary 5 s
        c = td.update([Detection((300, 120, 360, 180), "car", "vehicle", 0.9, 7)], zone, i * 0.1, True)
    assert c[0].dwell == pytest.approx(4.9, abs=1e-6)
    c = td.update([Detection((400, 120, 460, 180), "car", "vehicle", 0.9, 7)], zone, 5.0, True)
    assert c[0].dwell == 0.0


# --------------------------------------------------------------- evaluate
def test_evaluate_scoring(tmp_path):
    events = tmp_path / "events.jsonl"
    rows = [
        {"type": "alarm", "t": 14.0, "event_id": 1, "alarm_at": 14.0, "label": "vehicle", "ended": None},
        {"type": "event_end", "t": 26.0, "event_id": 1, "alarm_at": 14.0, "label": "vehicle", "ended": 26.0},
        {"type": "alarm", "t": 50.0, "event_id": 2, "alarm_at": 50.0, "label": "unknown", "ended": None},
        {"type": "event_end", "t": 55.0, "event_id": 2, "alarm_at": 50.0, "label": "unknown", "ended": 55.0},
    ]
    events.write_text("\n".join(json.dumps(r) for r in rows))
    gt = tmp_path / "gt.json"
    gt.write_text(json.dumps({"video": "x", "duration": 3600, "events": [
        {"start": 4, "end": 25, "should_alarm": True},
        {"start": 70, "end": 80, "should_alarm": True}]}))
    r = score_video(events, gt)
    assert r["detected"] == 1 and r["events"][0]["time_to_alarm"] == 10.0
    assert r["false_alarm_count"] == 1 and r["false_alarms_per_hour"] == 1.0
    s = aggregate([r])
    assert s["recall"] == 0.5
