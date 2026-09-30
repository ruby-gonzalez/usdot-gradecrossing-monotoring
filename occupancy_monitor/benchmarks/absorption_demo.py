"""How long does a stopped car stay detected? Background subtraction vs. this monitor.

A synthetic car drives onto the crossing and stops for ``--stop`` seconds.
For each background subtractor we measure, every second, the share of the
car's pixels still marked foreground, and whether the car still yields a blob
that passes the size filter Gael's pipeline uses (``min_area=3800``, which a
46x84 px car just passes). The occupancy monitor's status is reported alongside.

If ``pybgs`` (bgslibrary) is importable, real SuBSENSE is included; otherwise
OpenCV's MOG2 and KNN stand in (the local ``pybgs`` shim maps SuBSENSE to MOG2).

    python benchmarks/absorption_demo.py --stop 180 --fps 10
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from crossing_monitor import CrossingMonitor, MonitorConfig  # noqa: E402
from crossing_monitor.synth import Actor, Scene, _car, linear_stop  # noqa: E402


def subtractors():
    subs = {"MOG2 (OpenCV default)": cv2.createBackgroundSubtractorMOG2(detectShadows=False),
            "KNN (OpenCV default)": cv2.createBackgroundSubtractorKNN(detectShadows=False)}
    try:
        import pybgs
        if "shim" not in (pybgs.__file__ or ""):
            subs["SuBSENSE (bgslibrary)"] = pybgs.SuBSENSE()
    except Exception:
        pass
    return subs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stop", type=float, default=180.0, help="seconds the car stays")
    ap.add_argument("--fps", type=float, default=10.0)
    args = ap.parse_args()

    car = _car(3)
    t_stop_end = 3.0 + args.stop
    scene = Scene("absorption", t_stop_end + 5, args.fps,
                  [Actor(car, linear_stop(300, 20, 145, 360, 2.0, 0, t_stop_end))])
    car_box = (300, 145, 300 + car.shape[1], 145 + car.shape[0])
    subs = subtractors()
    monitor = CrossingMonitor(MonitorConfig(), scene.zone, (640, 360), [scene.empty_reference()])

    # Warm the subtractors up on the empty scene, as a running system would be.
    for i in range(int(20 * args.fps)):
        empty = scene.render(0.0)
        for s in subs.values():
            s.apply(empty)

    rows = []
    kernel_o = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel_c = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    for t, frame in scene.frames():
        status = monitor.process(frame, t).status
        if abs(t * args.fps - round(t) * args.fps) > 1e-6:
            for s in subs.values():
                s.apply(frame)
            continue
        row = {"t": round(t), "monitor": status}
        for name, s in subs.items():
            fg = s.apply(frame)
            fg = (fg > 127).astype(np.uint8) * 255
            x1, y1, x2, y2 = car_box
            cover = float((fg[y1:y2, x1:x2] > 0).mean())
            clean = cv2.morphologyEx(cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel_o), cv2.MORPH_CLOSE, kernel_c)
            n, _, stats, _ = cv2.connectedComponentsWithStats(clean[y1 - 5:y2 + 5, x1 - 5:x2 + 5], connectivity=8)
            blob = any(stats[k, cv2.CC_STAT_AREA] >= 3800 for k in range(1, n))
            row[name] = (cover, blob)
        rows.append(row)

    names = list(subs)
    print(f"Car stopped on the crossing from t=3 s to t={t_stop_end:.0f} s ({args.fps:g} fps).")
    print("Share of the car's pixels still foreground / blob passes min_area=3800 (Gael's filter):\n")
    header = f"{'t (s)':>6}  {'monitor':<9}" + "".join(f"{n:>26}" for n in names)
    print(header)
    marks = sorted({3, 5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 240, 300, 450, 600} | {int(t_stop_end) - 1})
    for row in rows:
        if row["t"] in marks and row["t"] <= t_stop_end:
            cells = "".join(f"{row[n][0] * 100:>18.0f}%  {'blob' if row[n][1] else '----':>5}" for n in names)
            print(f"{row['t']:>6}  {row['monitor']:<9}{cells}")

    print()
    for n in names:
        lost = next((r["t"] for r in rows if 4 <= r["t"] <= t_stop_end and not r[n][1]), None)
        print(f"{n}: car blob lost at {'never' if lost is None else f't={lost} s ({lost - 3} s after stopping)'}")
    alarm_rows = [r for r in rows if 13 <= r["t"] <= t_stop_end - 1]
    held = all(r["monitor"] == "ALARM" for r in alarm_rows)
    print(f"Occupancy monitor: ALARM from ~t=13 s {'held until the car left' if held else 'NOT held'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
