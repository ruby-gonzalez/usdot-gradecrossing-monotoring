"""Grade-crossing obstruction monitor based on zone occupancy vs an empty reference."""

from .config import MonitorConfig
from .pipeline import CrossingMonitor, FrameResult

__all__ = ["CrossingMonitor", "FrameResult", "MonitorConfig"]
