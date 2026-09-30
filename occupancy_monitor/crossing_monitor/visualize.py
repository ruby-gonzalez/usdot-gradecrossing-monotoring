"""Overlay rendering for annotated output videos."""

from __future__ import annotations

import cv2
import numpy as np

from .pipeline import FrameResult
from .zone import Zone

STATUS_COLORS = {
    "CLEAR": (60, 200, 60), "WARNING": (0, 190, 255), "ALARM": (0, 0, 255),
    "TRAIN": (255, 160, 0), "DEGRADED": (180, 80, 200), "INITIALIZING": (160, 160, 160),
}
GROUP_COLORS = {"vehicle": (0, 0, 255), "person": (255, 0, 255), "animal": (0, 128, 255),
                "train": (255, 160, 0), "gate": (255, 255, 0)}


def render(result: FrameResult, zone: Zone, alarm_seconds: float, cell_size: int,
           fps: float | None = None) -> np.ndarray:
    img = result.frame.copy()
    overlay = img.copy()

    if result.occupancy is not None and result.change is not None:
        rows, cols = result.occupancy.shape
        for r in range(rows):
            for c in range(cols):
                if not zone.cell_mask[r, c]:
                    continue
                x, y = c * cell_size, r * cell_size
                sec = result.occupancy[r, c]
                if sec > 0:
                    k = min(1.0, sec / max(alarm_seconds, 1e-3))
                    color = (0, int(255 * (1 - k)), 255)       # yellow -> red with dwell
                    cv2.rectangle(overlay, (x, y), (x + cell_size - 1, y + cell_size - 1), color, -1)
                elif result.change.uncertain[r, c]:
                    cv2.rectangle(overlay, (x, y), (x + cell_size - 1, y + cell_size - 1), (180, 80, 200), -1)
        img = cv2.addWeighted(overlay, 0.45, img, 0.55, 0)

    contours, _ = cv2.findContours(zone.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, contours, -1, (0, 220, 255), 1, cv2.LINE_AA)
    cv2.polylines(img, [np.round(zone.polygon).astype(np.int32)], True, (0, 220, 255), 1, cv2.LINE_AA)

    for d in result.detections:
        color = GROUP_COLORS.get(d.group, (200, 200, 200))
        x1, y1, x2, y2 = (int(v) for v in d.box)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 1)
        tag = d.name if d.track_id is None else f"{d.name}#{d.track_id}"
        cv2.putText(img, tag, (x1, max(10, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)

    for ev in result.events:
        color = STATUS_COLORS["ALARM" if ev.state == "alarm" else "WARNING"]
        x1, y1, x2, y2 = ev.bbox
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        text = f"#{ev.id} {ev.label(2)} {ev.dwell:.1f}s"
        cv2.putText(img, text, (x1, max(12, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    color = STATUS_COLORS.get(result.status, (255, 255, 255))
    cv2.rectangle(img, (0, 0), (img.shape[1], 24), (0, 0, 0), -1)
    cv2.putText(img, result.status, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    info = f"t={result.t:6.1f}s"
    if result.align is not None:
        info += f"  align={result.align.status}"
    if result.change is not None:
        info += f"  gain={result.change.gain:.2f}"
    if fps:
        info += f"  {fps:.0f} fps"
    cv2.putText(img, info, (130, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (230, 230, 230), 1, cv2.LINE_AA)
    return img
