"""Command line: run / make-reference / evaluate.

    python -m crossing_monitor run --video clip.mp4 --zone zone.json --out-dir out/clip
    python -m crossing_monitor make-reference --video clip.mp4 --zone zone.json --start 0 --duration 5 --out ref.png
    python -m crossing_monitor evaluate --runs-dir out --gt-dir ground_truth
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .config import MonitorConfig
from .evaluate import aggregate, format_table, score_video
from .events import JsonlSink
from .pipeline import CrossingMonitor
from .reference import Bootstrapper
from .visualize import render
from .zone import load_polygon, working_size


def _open(video: Path):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    return cap, fps, (w, h)


def run_video(video: Path, polygon: np.ndarray, out: Path, cfg: MonitorConfig,
              refs: list[np.ndarray] | None = None, write_video: bool = True, display: bool = False,
              start: float = 0.0, max_seconds: float | None = None,
              save_reference: bool = False) -> dict:
    """Process one video file; writes events.jsonl, status.jsonl, summary.json
    (and annotated.mp4) into ``out`` and returns the summary."""
    cap, fps, size = _open(video)
    out.mkdir(parents=True, exist_ok=True)
    sink = JsonlSink(out / "events.jsonl")
    monitor = CrossingMonitor(cfg, polygon, size, refs, event_sink=sink)
    (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))

    writer = None
    if write_video:
        writer = cv2.VideoWriter(str(out / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps, monitor.work_size)
    status_log = open(out / "status.jsonl", "w")
    start_frame = int(round(start * fps))
    if start_frame:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    n, last_status, t, saved_initial = 0, None, 0.0, False
    t0 = time.perf_counter()
    proc_time = 0.0
    counts: dict[str, float] = {}
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = (start_frame + n) / fps
        if max_seconds and t - start > max_seconds:
            break
        tic = time.perf_counter()
        res = monitor.process(frame, t)
        proc_time += time.perf_counter() - tic
        n += 1
        counts[res.status] = counts.get(res.status, 0.0) + 1.0 / fps
        if res.status != last_status:
            status_log.write(json.dumps({"t": round(t, 3), "status": res.status}) + "\n")
            last_status = res.status
        if writer is not None or display:
            vis = render(res, monitor.zone, cfg.occupancy.alarm_seconds, cfg.frame.cell_size,
                         fps=n / max(proc_time, 1e-6))
            if writer is not None:
                writer.write(vis)
            if display:
                cv2.imshow("crossing monitor", vis)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
        if save_reference and not saved_initial and monitor.reference is not None:
            monitor.reference.save(out / "reference_initial.png")
            saved_initial = True
    monitor.finish(t)
    if save_reference and monitor.reference is not None:
        monitor.reference.save(out / "reference_final.png")
    sink.close()
    status_log.close()
    if writer is not None:
        writer.release()
    if display:
        cv2.destroyAllWindows()

    wall = time.perf_counter() - t0
    summary = {
        "video": str(video), "frames": n, "video_seconds": round(n / fps, 2),
        "processing_fps": round(n / max(proc_time, 1e-6), 1),
        "wall_fps_including_io_and_render": round(n / max(wall, 1e-6), 1),
        "working_size": monitor.work_size, "zone_cells": int(monitor.zone.cell_mask.sum()),
        "status_seconds": {k: round(v, 2) for k, v in counts.items()},
        "events": [ev.record("summary", t, cfg.events.label_min_votes) for ev in monitor.events.history],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def cmd_run(args) -> int:
    overrides = {}
    if args.detector:
        overrides.setdefault("detector", {})["weights"] = args.detector
    if args.alarm_seconds is not None:
        overrides.setdefault("occupancy", {})["alarm_seconds"] = args.alarm_seconds
    if args.warning_seconds is not None:
        overrides.setdefault("occupancy", {})["warning_seconds"] = args.warning_seconds
    if args.bootstrap_seconds is not None:
        overrides.setdefault("reference", {})["bootstrap_seconds"] = args.bootstrap_seconds
    cfg = MonitorConfig.load(args.config, overrides)
    refs = [cv2.imread(str(p)) for p in args.reference] if args.reference else None
    if refs and any(r is None for r in refs):
        raise SystemExit("Could not read a --reference image")
    summary = run_video(args.video, load_polygon(args.zone), Path(args.out_dir), cfg, refs,
                        write_video=not args.no_video, display=args.display, start=args.start,
                        max_seconds=args.max_seconds, save_reference=args.save_reference)
    out = Path(args.out_dir)
    n = summary["frames"]
    alarms = [e for e in summary["events"] if e["alarm_at"] is not None]
    print(f"{args.video.name}: {n} frames, {summary['processing_fps']} fps processing; "
          f"{len(summary['events'])} events, {len(alarms)} alarms -> {out}")
    for e in summary["events"]:
        print(f"  event #{e['event_id']} {e['label']:<8} start {e['started']:6.1f}s  "
              f"alarm {e['alarm_at'] if e['alarm_at'] is not None else '-':>6}  end {e['ended']:6.1f}s "
              f"({e['end_reason']}) dwell {e['max_dwell']:.1f}s sources={e['sources']}")
    return 0


def cmd_make_reference(args) -> int:
    """Temporal median of a span the operator has verified is EMPTY."""
    cfg = MonitorConfig.load(args.config)
    cap, fps, size = _open(args.video)
    polygon = load_polygon(args.zone) if args.zone else None
    work = working_size(*size, cfg.frame)
    zone_mask = None
    if polygon is not None:
        from .zone import Zone
        zone_mask = Zone.build(polygon, size, work, cfg.frame, cfg.zone).mask
    cfg.reference.bootstrap_seconds = args.duration
    boot = Bootstrapper(cfg.reference, cfg.alignment, zone_mask)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(args.start * fps))
    i = 0
    ref = None
    while ref is None:
        ok, frame = cap.read()
        if not ok:
            break
        ref = boot.add(cv2.resize(frame, work, interpolation=cv2.INTER_AREA), args.start + i / fps)
        i += 1
    if ref is not None:
        ref.save(args.out)
    elif len(boot.samples) >= 3:   # video ended before the requested duration
        cv2.imwrite(str(args.out), np.median(np.stack(boot.samples), axis=0).astype(np.uint8))
    else:
        raise SystemExit("Not enough frames for a reference")
    print(f"Wrote {args.out} ({len(boot.samples)} samples, {work[0]}x{work[1]})")
    return 0


def cmd_evaluate(args) -> int:
    results = []
    for gt in sorted(Path(args.gt_dir).glob("*.json")):
        events = Path(args.runs_dir) / gt.stem / "events.jsonl"
        if not events.exists():
            print(f"skip {gt.stem}: no {events}", file=sys.stderr)
            continue
        summary_path = events.parent / "summary.json"
        duration = json.loads(summary_path.read_text())["video_seconds"] if summary_path.exists() else None
        results.append(score_video(events, gt, args.tolerance, duration))
    if not results:
        raise SystemExit("No runs matched the ground-truth files")
    summary = aggregate(results)
    print(format_table(results, summary))
    if args.out:
        Path(args.out).write_text(json.dumps({"summary": summary, "videos": results}, indent=2))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="crossing_monitor", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="Monitor a video")
    r.add_argument("--video", type=Path, required=True)
    r.add_argument("--zone", type=Path, required=True, help="danger-zone polygon JSON (source pixels)")
    r.add_argument("--out-dir", type=Path, required=True)
    r.add_argument("--config", type=Path, help="YAML config (defaults otherwise)")
    r.add_argument("--reference", type=Path, action="append",
                   help="verified-empty reference image; repeat for a day/night bank")
    r.add_argument("--detector", help="Ultralytics weights, e.g. yolo11n.pt (optional)")
    r.add_argument("--alarm-seconds", type=float)
    r.add_argument("--warning-seconds", type=float)
    r.add_argument("--bootstrap-seconds", type=float, help="reference median window when no --reference")
    r.add_argument("--start", type=float, default=0.0, help="start offset (s)")
    r.add_argument("--max-seconds", type=float)
    r.add_argument("--save-reference", action="store_true")
    r.add_argument("--no-video", action="store_true", help="skip the annotated video")
    r.add_argument("--display", action="store_true")
    r.set_defaults(func=cmd_run)

    m = sub.add_parser("make-reference", help="Build an empty-crossing reference image")
    m.add_argument("--video", type=Path, required=True)
    m.add_argument("--zone", type=Path)
    m.add_argument("--start", type=float, default=0.0)
    m.add_argument("--duration", type=float, default=5.0)
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--config", type=Path)
    m.set_defaults(func=cmd_make_reference)

    e = sub.add_parser("evaluate", help="Score runs against ground truth")
    e.add_argument("--runs-dir", type=Path, required=True, help="contains <clip>/events.jsonl")
    e.add_argument("--gt-dir", type=Path, required=True, help="contains <clip>.json")
    e.add_argument("--tolerance", type=float, default=1.0)
    e.add_argument("--out", type=Path)
    e.set_defaults(func=cmd_evaluate)

    args = p.parse_args(argv)
    return args.func(args)
