#!/usr/bin/env python3
"""Standalone optical-flow + texture-stagnation prototype ("Option 3").

The optical idea
----------------
A stalled vehicle / dropped debris produces a very specific signature:

    high spatial EDGE texture   AND   near-zero optical FLOW

An empty crossing has low flow but also low texture (smooth asphalt / rail).
Normal crossing traffic has high texture but also high flow (it is moving).
Only a stationary physical mass has BOTH high texture and zero flow at once.

    stagnant(x,y) = ( |grad(x,y)| > tau_edge )  AND  ( |flow(x,y)| < eps )  AND  (x,y) in ROI

Stagnant pixels are grouped into connected components, each tracked frame-to-
frame by bbox IoU. A component that stays stagnant inside the ROI for
`dwell_frames` consecutive frames raises an ALARM.

Why this is different from BGS / ref-diff
-----------------------------------------
* No background model  -> nothing gets "absorbed"; a car stopped for 10 minutes
  stays lit for all 10 minutes.
* The WHOLE textured body reads stagnant (edges + zero flow everywhere on it),
  not just a hollow boundary outline -> no fragmented-blob problem.
* Pixel-region dwell with IoU continuity -> no DeepSORT confirmation / track
  fragmentation fragility.

This is a PROTOTYPE on purpose. It does NOT touch new_pipeline.py.

Scope of this prototype vs. the full Gemini "Option 3"
------------------------------------------------------
Implemented here:
  * dense Farneback optical flow
  * Sobel edge-gradient texture test
  * ROI-masked stagnation field
  * perspective-scaled min-area connected-component filter
  * IoU dwell state machine + alarm interval logging
Deferred (future work, noted but NOT built):
  * rail-seg auto-calibration (RANSAC polynomial ROI from the UTCRS model) --
    for now we reuse the manual zone JSON, same as ref_diff_prototype.py.
  * directional flow projection onto the rail-normal (v_perp) -- we use the
    isotropic flow magnitude |v|, which already isolates fully-stopped objects.
  * Census transform for illumination invariance -- plain Sobel for now.

`run_optflow_clip` returns an `annotate_full_video`-shaped summary dict so the
existing scorers (score_refdiff_v3.py style) can consume it unchanged.

Usage (single clip)
-------------------
    python bgs_playground/optflow_prototype.py \
        --video      <clip.mp4> \
        --zone-json  <zone.json> \
        --output-dir bgs_playground/optflow_output \
        --dwell-frames 90 \
        --flow-eps 0.5 --edge-thresh 35 \
        --annotate
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


# --------------------------------------------------------------------------- #
# Small standalone helpers (kept local so this prototype pulls in no heavy deps
# -- no pybgs, no torch, no deep_sort).
# --------------------------------------------------------------------------- #
def load_zone_json(path: Path) -> np.ndarray:
    """Nx2 polygon from a bare list or {'vertices'|'polygon'|'points': ...}."""
    data = json.loads(Path(path).read_text())
    if isinstance(data, dict):
        data = data.get("vertices") or data.get("polygon") or data.get("points")
    zone = np.asarray(data, dtype=np.float32)
    if zone.ndim != 2 or zone.shape[1] != 2 or len(zone) < 3:
        raise ValueError(f"{path} must be an Nx2 polygon or dict with vertices/polygon/points")
    return zone


def roi_mask_from_zone(zone: np.ndarray, height: int, width: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [zone.astype(np.int32)], 255)
    return mask


def bbox_iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / float(area_a + area_b - inter)


# --------------------------------------------------------------------------- #
# Core per-frame operators
# --------------------------------------------------------------------------- #
def edge_gradient(gray, tau_edge):
    """Sobel gradient magnitude + a binary edge/texture mask (uint8 0/255)."""
    sx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(sx, sy)
    edge = (grad >= tau_edge).astype(np.uint8) * 255
    return grad, edge


_FARNEBACK = dict(pyr_scale=0.5, levels=3, winsize=15,
                  iterations=3, poly_n=5, poly_sigma=1.2, flags=0)


def flow_magnitude(prev_gray, gray):
    """Dense Farneback flow magnitude (px/frame) per pixel."""
    flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, **_FARNEBACK)
    return cv2.magnitude(flow[..., 0], flow[..., 1])


def min_area_at(y, height, a0, floor):
    """Perspective-scaled minimum component area: A0 * (y/H)^2, floored."""
    return max(float(floor), a0 * (y / float(height)) ** 2)


# --------------------------------------------------------------------------- #
# Clip runner
# --------------------------------------------------------------------------- #
def run_optflow_clip(video_path, zone, *, dwell_frames=90,
                     flow_eps=0.5, edge_thresh=35.0,
                     a0=1200.0, min_area_floor=300.0,
                     close_kernel=5, open_kernel=0, blur=0, iou_thresh=0.5,
                     keep_alive_frames=15,
                     out_dir=None, annotate=False, clip_label=None,
                     progress_every=0):
    """Run the optical-flow stagnation pipeline on one clip.

    Returns an `annotate_full_video`-shaped summary dict.
    """
    video_path = Path(video_path)
    zone = np.asarray(zone, dtype=np.float32)
    label = clip_label or video_path.stem

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    eff_fps = fps if fps and fps > 0 else 30.0
    dt = 1.0 / eff_fps
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    dwell_seconds = dwell_frames / eff_fps

    roi = roi_mask_from_zone(zone, height, width)
    kernel = (cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_kernel, close_kernel))
              if close_kernel and close_kernel > 0 else None)
    open_k = (cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_kernel, open_kernel))
              if open_kernel and open_kernel > 0 else None)

    # Visual outputs.
    mask_writer = annot_writer = None
    if annotate and out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        mask_writer = cv2.VideoWriter(str(out_dir / f"{label}_masks.mp4"),
                                      fourcc, fps, (width * 3, height))
        annot_writer = cv2.VideoWriter(str(out_dir / f"{label}_annotated.mp4"),
                                       fourcc, fps, (width, height))

    # IoU dwell tracks: list of dicts {bbox, dwell_s, last_seen}.
    tracks = []
    next_tid = 0

    # Alarm state machine (mirrors annotate_full_video / ref_diff_prototype).
    alarm_intervals = []
    alarm_active = False
    alarm_start_frame = None
    prev_status = "CLEAR"
    frame_no = -1
    prev_gray = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_no += 1

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if blur and blur >= 3:
            k = (blur | 1, blur | 1)
            gray = cv2.GaussianBlur(gray, k, 0)

        grad, edge = edge_gradient(gray, edge_thresh)

        if prev_gray is None:
            # No flow on the first frame -> nothing stagnant yet.
            mag = np.zeros((height, width), dtype=np.float32)
            stagnant = np.zeros((height, width), dtype=np.uint8)
        else:
            mag = flow_magnitude(prev_gray, gray)
            low_flow = (mag < flow_eps).astype(np.uint8) * 255
            stagnant = cv2.bitwise_and(edge, low_flow)
            stagnant = cv2.bitwise_and(stagnant, roi)
            if open_k is not None:
                stagnant = cv2.morphologyEx(stagnant, cv2.MORPH_OPEN, open_k)
            if kernel is not None:
                stagnant = cv2.morphologyEx(stagnant, cv2.MORPH_CLOSE, kernel)
        prev_gray = gray

        # Connected components -> candidate stagnant blobs (perspective min area).
        detections = []  # (bbox, centroid)
        if stagnant.any():
            n, _, stats, centroids = cv2.connectedComponentsWithStats(stagnant, 8)
            for i in range(1, n):
                area = stats[i, cv2.CC_STAT_AREA]
                cx, cy = centroids[i]
                if area < min_area_at(cy, height, a0, min_area_floor):
                    continue
                x = stats[i, cv2.CC_STAT_LEFT]
                y = stats[i, cv2.CC_STAT_TOP]
                w = stats[i, cv2.CC_STAT_WIDTH]
                h = stats[i, cv2.CC_STAT_HEIGHT]
                detections.append(((x, y, x + w, y + h), (cx, cy)))

        # Greedy IoU matching of detections to existing dwell tracks.
        used = set()
        for det_bbox, _ in detections:
            best, best_iou = None, iou_thresh
            for ti, tr in enumerate(tracks):
                if ti in used:
                    continue
                iou = bbox_iou(det_bbox, tr["bbox"])
                if iou >= best_iou:
                    best, best_iou = ti, iou
            if best is not None:
                tr = tracks[best]
                tr["dwell_s"] += dt
                tr["bbox"] = det_bbox
                tr["last_seen"] = frame_no
                used.add(best)
            else:
                tracks.append({"id": next_tid, "bbox": det_bbox,
                               "dwell_s": dt, "last_seen": frame_no})
                used.add(len(tracks) - 1)
                next_tid += 1

        # Drop tracks not seen within the keep-alive grace window.
        tracks = [t for t in tracks
                  if frame_no - t["last_seen"] <= keep_alive_frames]

        status = "ALARM" if any(t["dwell_s"] >= dwell_seconds
                                and t["last_seen"] == frame_no
                                for t in tracks) else "CLEAR"

        t_sec = frame_no / eff_fps
        if status == "ALARM" and prev_status == "CLEAR":
            alarm_active = True
            alarm_start_frame = frame_no
            print(f"[{label}] frame {frame_no} (t={t_sec:.1f}s): CLEAR -> ALARM", flush=True)
        elif status == "CLEAR" and prev_status == "ALARM":
            dur = (frame_no - alarm_start_frame) / eff_fps
            alarm_intervals.append({
                "start_frame": alarm_start_frame, "end_frame": frame_no,
                "start_s": round(alarm_start_frame / eff_fps, 2),
                "duration_s": round(dur, 2),
            })
            print(f"[{label}] frame {frame_no} (t={t_sec:.1f}s): ALARM -> CLEAR "
                  f"(lasted {dur:.1f}s)", flush=True)
            alarm_active = False
        prev_status = status

        if progress_every and (frame_no + 1) % progress_every == 0:
            print(f"[{label}] processed {frame_no + 1} frames", flush=True)

        if mask_writer is not None:
            mag_vis = np.clip(mag * 20, 0, 255).astype(np.uint8)
            panels = [
                _label_panel(cv2.cvtColor(edge, cv2.COLOR_GRAY2BGR), "EDGE (texture)"),
                _label_panel(cv2.cvtColor(mag_vis, cv2.COLOR_GRAY2BGR), "FLOW mag"),
                _label_panel(cv2.cvtColor(stagnant, cv2.COLOR_GRAY2BGR), "STAGNANT (in ROI)"),
            ]
            mask_writer.write(np.hstack(panels))
        if annot_writer is not None:
            vis = frame.copy()
            cv2.polylines(vis, [zone.astype(np.int32)], True, (0, 255, 255), 2)
            for t in tracks:
                x1, y1, x2, y2 = t["bbox"]
                fired = t["dwell_s"] >= dwell_seconds
                color = (0, 0, 255) if fired else (0, 200, 255)
                cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
                cv2.putText(vis, f"{t['dwell_s']:.1f}s", (x1, max(0, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
            color = (0, 0, 255) if status == "ALARM" else (0, 255, 0)
            cv2.putText(vis, f"optflow: {status}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
            annot_writer.write(vis)

    cap.release()
    if mask_writer is not None:
        mask_writer.release()
    if annot_writer is not None:
        annot_writer.release()

    if alarm_active and alarm_start_frame is not None:
        dur = (frame_no + 1 - alarm_start_frame) / eff_fps
        alarm_intervals.append({
            "start_frame": alarm_start_frame, "end_frame": frame_no,
            "start_s": round(alarm_start_frame / eff_fps, 2),
            "duration_s": round(dur, 2),
        })
        print(f"[{label}] end of clip: ALARM still active (lasted {dur:.1f}s)", flush=True)

    total_alarm_s = round(sum(iv["duration_s"] for iv in alarm_intervals), 2)
    return {
        "clip": label,
        "label": label,
        "video": str(video_path),
        "variant": "optflow",
        "flow_eps": flow_eps,
        "edge_thresh": edge_thresh,
        "open_kernel": open_kernel,
        "close_kernel": close_kernel,
        "dwell_frames": dwell_frames,
        "fps": eff_fps,
        "frames": frame_no + 1,
        "final_verdict": "ALARM" if alarm_intervals else "CLEAR",
        "num_alarm_intervals": len(alarm_intervals),
        "total_alarm_seconds": total_alarm_s,
        "alarm_intervals": alarm_intervals,
    }


def _label_panel(mask_bgr, text):
    cv2.putText(mask_bgr, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 255, 255), 2, cv2.LINE_AA)
    return mask_bgr


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", required=True, type=Path)
    p.add_argument("--zone-json", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--dwell-frames", type=int, default=90)
    p.add_argument("--flow-eps", type=float, default=0.5,
                   help="Max flow magnitude (px/frame) counted as 'stationary'.")
    p.add_argument("--edge-thresh", type=float, default=35.0,
                   help="Min Sobel gradient magnitude counted as 'textured'.")
    p.add_argument("--a0", type=float, default=1200.0,
                   help="Perspective area base: min area = A0*(y/H)^2.")
    p.add_argument("--min-area-floor", type=float, default=300.0)
    p.add_argument("--close-kernel", type=int, default=5,
                   help="Morphological close on the stagnation mask (0 disables).")
    p.add_argument("--open-kernel", type=int, default=0,
                   help="Morphological open on the stagnation mask BEFORE close, to "
                        "strip speckle noise (0 disables). Try 3-5.")
    p.add_argument("--blur", type=int, default=0,
                   help="Optional Gaussian pre-blur on grayscale (0 disables).")
    p.add_argument("--iou-thresh", type=float, default=0.5)
    p.add_argument("--keep-alive-frames", type=int, default=15,
                   help="Frames a dwell track survives without a match (occlusion grace).")
    p.add_argument("--annotate", action="store_true")
    p.add_argument("--progress-every", type=int, default=100)
    return p.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    zone = load_zone_json(args.zone_json)
    summary = run_optflow_clip(
        args.video, zone,
        dwell_frames=args.dwell_frames,
        flow_eps=args.flow_eps, edge_thresh=args.edge_thresh,
        a0=args.a0, min_area_floor=args.min_area_floor,
        close_kernel=args.close_kernel, open_kernel=args.open_kernel, blur=args.blur,
        iou_thresh=args.iou_thresh, keep_alive_frames=args.keep_alive_frames,
        out_dir=args.output_dir, annotate=args.annotate,
        progress_every=args.progress_every,
    )
    out_json = args.output_dir / f"{args.video.stem}_optflow.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"Saved alarm summary to: {out_json}", flush=True)
    print(f"[{summary['label']}] optflow verdict={summary['final_verdict']} "
          f"alarm_s={summary['total_alarm_seconds']}", flush=True)


if __name__ == "__main__":
    main()
