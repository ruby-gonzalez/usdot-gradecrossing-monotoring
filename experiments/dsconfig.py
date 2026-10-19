"""Which labelled dataset the evaluation scripts score against, and a suffix for their output files.

    RCS_DATASET=railway_crossing_stops_v4 RCS_TAG=_v4 python <script>      # default: v2, no suffix (original runs)
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DS = Path(os.environ.get("RCS_DATASET", "railway_crossing_stops_v2"))
DS = DS if DS.is_absolute() else ROOT / "data" / DS
TAG = os.environ.get("RCS_TAG", "")


def tagged(name: str) -> str:
    """'fix1_results.md' -> 'fix1_results_v4.md' when RCS_TAG=_v4."""
    stem, _, ext = name.rpartition(".")
    return f"{stem}{TAG}.{ext}" if stem else f"{name}{TAG}"
