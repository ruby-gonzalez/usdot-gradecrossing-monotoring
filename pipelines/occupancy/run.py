"""Occupancy-monitor pipeline (no deep learning required; YOLO optional).

Per-cell comparison against an empty-crossing reference, dwell timers in seconds, stability
gate, selective reference update. Thin wrapper around `occupancy_monitor/crossing_monitor`
(see occupancy_monitor/README.md); all its options are passed through.

    python -m pipelines.occupancy.run --video rec.MP4 --zone zone.json --out-dir out/occupancy \
        [--reference empty.png] [--alarm-seconds 3] [--detector weights/yolo11n.pt] [--no-video]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "occupancy_monitor"))
from crossing_monitor.cli import main as cli_main  # noqa: E402


def main() -> int:
    return cli_main(["run", *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
