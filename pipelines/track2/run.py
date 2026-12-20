"""Track 2 standalone pipeline: 'is anything in the crossing?'

Raises an alert when ANY box (vehicle or person, any YOLO class) has >= 5 % of its
bottom quarter inside the crossing area (rail zone + too-close areas), for 3 s or more
(gaps of up to 2 s bridged).  YOLO11m at 5 fps.

This is the Track 2 logic from the best pipeline (pipelines/best/run.py, E43), extracted
for standalone use — e.g. for benchmarking on the Jetson or running without V-JEPA.

Usage:
    # Standard (PyTorch weights):
    python -m pipelines.track2.run --video V.MP4 --zones Z.json --out-dir runs/track2

    # TensorRT (Jetson — build the engine first with scripts/export_trt.py):
    python -m pipelines.track2.run --video V.MP4 --zones Z.json --out-dir runs/track2 \\
        --weights weights/yolo11m_trt960_fp16_b1.engine --device cuda

Zones format: data/zones_v2  {"rail": [[x,y],...], "approach": [[[x,y],...], ...]}
  (same format as the best pipeline; NOT the single-polygon zone.json of yolo_only)

Writes:
  detections.json   raw YOLO boxes per frame (cached and reused on re-runs)
  track2.json       {"t", "occupied", "alerts": [[start, end], ...]}
  summary.json      counts + timing
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from pipelines.common.geometry import DrawnZones, alert_intervals
from pipelines.common.yolo import detect_video

# Track 2 uses YOLO11m (better night performance) and all classes, including person.
# The occupied() check already includes persons via the zone footprint — the class
# filter in detect_video keeps person (class 0) by default.
_DEFAULT_WEIGHTS = "weights/yolo11m.pt"


def run(
    video: str,
    zones_path: str,
    out_dir: Path,
    weights: str = _DEFAULT_WEIGHTS,
    imgsz: int = 960,
    device: str | None = None,
    rate: float = 5.0,
    min_occ_s: float = 3.0,
    max_gap_s: float = 2.0,
    max_seconds: float | None = None,
    batch: int = 1,
) -> dict:
    """Run Track 2 on a video.  Returns a summary dict."""
    out_dir.mkdir(parents=True, exist_ok=True)
    det_path = out_dir / "detections.json"

    tic = time.perf_counter()
    if det_path.exists():
        det = json.loads(det_path.read_text())
        print(f"[track2] reusing cached detections: {det_path}", flush=True)
    else:
        print(f"[track2] running YOLO ({weights}) on {video} ...", flush=True)
        det = detect_video(
            video,
            weights=weights,
            imgsz=imgsz,
            device=device,
            rate=rate,
            max_seconds=max_seconds,
            batch=batch,
        )
        det_path.write_text(json.dumps(det))
    t_detect = time.perf_counter() - tic

    zones = DrawnZones.load(zones_path, tuple(det["size"]))

    # Per-frame occupancy: any box with >= 5 % of its bottom quarter in the area
    frame_times = [f["t"] for f in det["frames"]]
    occupied = [zones.occupied(f["boxes"]) for f in det["frames"]]

    alerts = alert_intervals(frame_times, occupied, min_s=min_occ_s, gap_s=max_gap_s)
    duration = frame_times[-1] if frame_times else 0.0

    t2 = {"t": frame_times, "occupied": occupied, "alerts": alerts}
    (out_dir / "track2.json").write_text(json.dumps(t2))

    summary = {
        "pipeline": "track2",
        "video": str(video),
        "zones": str(zones_path),
        "weights": weights,
        "imgsz": imgsz,
        "rate_fps": rate,
        "min_occ_s": min_occ_s,
        "max_gap_s": max_gap_s,
        "video_seconds": round(duration, 1),
        "frames_analysed": len(frame_times),
        "frames_occupied": int(sum(occupied)),
        "alerts": len(alerts),
        "alerts_per_hour": round(len(alerts) / max(duration / 3600, 1e-6), 1),
        "detect_seconds": round(t_detect, 1),
        "speed_x": round(duration / max(t_detect, 1e-6), 1),   # e.g. 6.5x = 6.5 min of video per 1 min of compute
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))

    print(
        f"[track2] {len(alerts)} alerts in {round(duration/60, 1)} min of video "
        f"({round(t_detect, 1)} s compute, {summary['speed_x']}x real-time)",
        flush=True,
    )
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, help="Path to the .MP4 recording")
    ap.add_argument("--zones", required=True, help="Path to zones JSON (data/zones_v2 format)")
    ap.add_argument("--out-dir", required=True, type=Path, help="Output directory")
    ap.add_argument("--weights", default=_DEFAULT_WEIGHTS,
                    help="YOLO weights (.pt) or TRT engine (.engine built by scripts/export_trt.py)")
    ap.add_argument("--imgsz", type=int, default=960, help="Inference image size (must match the .engine if using TRT)")
    ap.add_argument("--device", default=None, help="'cuda', 'cpu', or leave blank for auto")
    ap.add_argument("--rate", type=float, default=5.0, help="Frames per second to sample from the video")
    ap.add_argument("--batch", type=int, default=1,
                    help="Batch size for YOLO inference (1 = live / TRT single-frame; 16 = fast offline)")
    ap.add_argument("--min-occ-s", type=float, default=3.0, help="Minimum occupied duration to raise an alert (s)")
    ap.add_argument("--max-gap-s", type=float, default=2.0, help="Maximum gap to bridge between occupied frames (s)")
    ap.add_argument("--max-seconds", type=float, default=None, help="Stop after this many seconds (smoke tests)")
    a = ap.parse_args()

    summary = run(
        a.video, a.zones, a.out_dir,
        weights=a.weights,
        imgsz=a.imgsz,
        device=a.device,
        rate=a.rate,
        min_occ_s=a.min_occ_s,
        max_gap_s=a.max_gap_s,
        max_seconds=a.max_seconds,
        batch=a.batch,
    )
    import json as _json
    print(_json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
