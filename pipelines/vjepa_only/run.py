"""V-JEPA-only pipeline: frozen V-JEPA 2 features + per-camera reference + 3 s persistence.

ALARM (candidate) when some patch of the danger zone stays different from the camera's
normal view for ~3 s. Knows nothing about vehicles or rails: catches anything that stops
(including unknown objects) but cannot tell 'on the rail' from 'just before it'.

    python -m pipelines.vjepa_only.run --video rec.MP4 --zone zone.json --out-dir out/vjepa \
        [--threshold 0.25] [--reference-video other.MP4] [--n-ref 40] [--device mps] [--max-seconds 120]

Writes reference.npy and scan.npz (reused if present), alarms.json, summary.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from pipelines.common.geometry import Zone
from pipelines.common.vjepa import VJepa, persistence_candidates, zone_grid


def run(video: str, zone_path: str, out_dir: Path, threshold: float = 0.25, reference_video: str | None = None,
        n_ref: int = 40, device: str | None = None, max_seconds: float | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    tic = time.perf_counter()
    ref_path, scan_path = out_dir / "reference.npy", out_dir / "scan.npz"
    model = None
    if ref_path.exists():
        ref = np.load(ref_path)
    else:
        model = VJepa(device=device)
        ref = model.reference(reference_video or video, n_ref)
        np.save(ref_path, ref.astype(np.float16))
    ref = ref.astype(np.float32)
    if scan_path.exists():
        d = np.load(scan_path); times, dist = d["t"], d["dist"].astype(np.float32)
    else:
        model = model or VJepa(device=device)
        times, dist = model.scan(video, ref, max_seconds=max_seconds)
        np.savez_compressed(scan_path, t=times, dist=dist.astype(np.float16))
    cap = cv2.VideoCapture(str(video))
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    grid = zone_grid(Zone.load(zone_path, size).mask)
    alarms = persistence_candidates(times, dist, grid, threshold)
    duration = float(times[-1]) if len(times) else 0.0
    summary = {"pipeline": "vjepa_only", "video": str(video), "zone": str(zone_path), "threshold": threshold,
               "reference_video": reference_video or str(video), "n_ref": n_ref, "video_seconds": round(duration, 1),
               "alarms": len(alarms), "alarms_per_hour": round(len(alarms) / max(duration / 3600, 1e-6), 1),
               "seconds": round(time.perf_counter() - tic, 1)}
    (out_dir / "alarms.json").write_text(json.dumps(alarms, indent=1))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True); ap.add_argument("--zone", required=True)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--threshold", type=float, default=0.25)
    ap.add_argument("--reference-video"); ap.add_argument("--n-ref", type=int, default=40)
    ap.add_argument("--device"); ap.add_argument("--max-seconds", type=float)
    a = ap.parse_args()
    print(json.dumps(run(a.video, a.zone, a.out_dir, a.threshold, a.reference_video, a.n_ref, a.device,
                         a.max_seconds), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
