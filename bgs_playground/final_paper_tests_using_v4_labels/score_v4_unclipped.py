#!/usr/bin/env python3
"""Score blob-BGS or optical-flow pipeline on full unclipped data_v4 videos.

For each recording, runs the selected pipeline on the full .MP4 and scores
every labeled segment from segments.csv against the resulting alarm timeline.

Scoring rules (--tolerance TOL, default 2.0 s):
  ALARM segment (flag_recommended=TRUE):
    TP  if any alarm interval overlaps [event_start_s - TOL, event_end_s + TOL]
    FN  otherwise
  CLEAR segment (flag_recommended=FALSE):
    FP  if any alarm interval overlaps [event_start_s, event_end_s]
    TN  otherwise
  Segments are scored independently (overlapping windows double-count).

Usage:
  python score_v4_unclipped.py --pipeline blob   --workers 2
  python score_v4_unclipped.py --pipeline optflow --workers 4 --dwell-frames 120
  python score_v4_unclipped.py --pipeline both   --workers 2 --output-dir results/
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# This script lives in final_paper_tests_using_v4_labels/.
# BGS_DIR is the parent bgs_playground/ where new_pipeline.py and optflow_prototype.py live.
BASE    = Path(__file__).resolve().parent          # .../final_paper_tests_using_v4_labels/
BGS_DIR = BASE.parent                              # .../bgs_playground/
DATA_V4  = BASE / "data_v4"
CSV_PATH = DATA_V4 / "segments - segments.csv"

# Zone files from data_set_v3 — same cameras / same sites.
# Prefer the manually-expanded ROI if present.
DS3 = BGS_DIR / "data_set_v3"


def _zone(site: str) -> Path:
    ref = DS3 / site / "reference"
    exp = ref / f"{site}_zone_expanded.json"
    return exp if exp.exists() else ref / f"{site}_zone.json"


SITE_ZONE = {
    "10th": _zone("10th"),
    "bicentennial": _zone("bicentennial"),
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_segments() -> list[dict]:
    rows = []
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row["event_start_s"] = float(row["event_start_s"]) if row["event_start_s"].strip() else 0.0
            row["event_end_s"]   = float(row["event_end_s"])   if row["event_end_s"].strip()   else 0.0
            row["clip_start_s"]  = float(row["clip_start_s"])  if row["clip_start_s"].strip()  else 0.0
            row["clip_end_s"]    = float(row["clip_end_s"])     if row["clip_end_s"].strip()    else 0.0
            row["flag_recommended"] = row["flag_recommended"].strip().upper() == "TRUE"
            rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

def alarm_overlaps(alarm_intervals: list[dict], t_start: float, t_end: float) -> bool:
    """True if any alarm interval has non-zero overlap with [t_start, t_end)."""
    for iv in alarm_intervals:
        a_s = iv["start_s"]
        a_e = a_s + iv["duration_s"]
        if a_s < t_end and a_e > t_start:
            return True
    return False


def score_segment(row: dict, alarm_intervals: list[dict], tolerance: float) -> str:
    """Return 'TP', 'FN', 'FP', or 'TN' for one segment."""
    is_alarm = row["flag_recommended"]
    if is_alarm:
        t_start = row["event_start_s"] - tolerance
        t_end   = row["event_end_s"]   + tolerance
        return "TP" if alarm_overlaps(alarm_intervals, t_start, t_end) else "FN"
    else:
        t_start = row["event_start_s"]
        t_end   = row["event_end_s"]
        # Fall back to clip window if event window is degenerate.
        if t_end <= t_start:
            t_start = row["clip_start_s"]
            t_end   = row["clip_end_s"]
        return "FP" if alarm_overlaps(alarm_intervals, t_start, t_end) else "TN"


# ---------------------------------------------------------------------------
# Pipeline workers (each runs in its own process)
# ---------------------------------------------------------------------------

def _run_blob(video_path_str: str, zone_json_str: str, dwell_frames: int,
              out_path: str | None = None) -> list[dict]:
    sys.path.insert(0, str(BGS_DIR))
    from new_pipeline import annotate_full_video, load_zone_json, read_first_frame
    video_path = Path(video_path_str)
    zone = load_zone_json(Path(zone_json_str))
    _, fps, width, height = read_first_frame(video_path)
    summary = annotate_full_video(
        video_path, zone, out_path, fps, width, height,
        dwell_frames=dwell_frames,
        display=False,
        min_gate_aspect=0,
    )
    return summary["alarm_intervals"]


def _run_optflow(video_path_str: str, zone_json_str: str, dwell_frames: int,
                 flow_eps: float, open_kernel: int,
                 annot_out_dir: str | None = None) -> list[dict]:
    sys.path.insert(0, str(BGS_DIR))
    from optflow_prototype import load_zone_json, run_optflow_clip
    video_path = Path(video_path_str)
    zone = load_zone_json(Path(zone_json_str))
    annotate = annot_out_dir is not None
    summary = run_optflow_clip(
        video_path, zone,
        dwell_frames=dwell_frames,
        flow_eps=flow_eps,
        open_kernel=open_kernel,
        out_dir=annot_out_dir,
        annotate=annotate,
        progress_every=300,
    )
    return summary["alarm_intervals"]


# ---------------------------------------------------------------------------
# Single-recording runner (called from the process pool)
# ---------------------------------------------------------------------------

def run_recording(recording_file: str, site: str, zone_json: str,
                  pipeline: str, dwell_frames: int,
                  flow_eps: float, open_kernel: int,
                  annot_out_dir: str | None = None) -> tuple[str, list[dict]]:
    """Run the pipeline on one full recording. Returns (recording_file, alarm_intervals)."""
    video_path = str(DATA_V4 / recording_file)
    rec_stem = Path(recording_file).stem  # e.g. DSCF0270

    if pipeline == "blob":
        out_path = str(Path(annot_out_dir) / f"{site}_{rec_stem}_annotated.mp4") \
                   if annot_out_dir else None
        intervals = _run_blob(video_path, zone_json, dwell_frames, out_path)
    else:
        rec_out_dir = str(Path(annot_out_dir) / f"{site}_{rec_stem}") \
                      if annot_out_dir else None
        if rec_out_dir:
            Path(rec_out_dir).mkdir(parents=True, exist_ok=True)
        intervals = _run_optflow(video_path, zone_json, dwell_frames, flow_eps, open_kernel,
                                 rec_out_dir)
    return recording_file, intervals


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def metrics(tp: int, tn: int, fp: int, fn: int) -> dict:
    total = tp + tn + fp + fn
    prec  = tp / (tp + fp) if (tp + fp) else 0.0
    rec   = tp / (tp + fn) if (tp + fn) else 0.0
    f1    = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    acc   = (tp + tn) / total if total else 0.0
    return dict(tp=tp, tn=tn, fp=fp, fn=fn,
                accuracy=round(acc * 100, 2),
                precision=round(prec * 100, 2),
                recall=round(rec * 100, 2),
                f1=round(f1, 4))


def write_report(out_dir: Path, pipeline: str, segment_results: list[dict],
                 per_rec: dict, overall: dict, args_dict: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = pipeline

    # JSON
    json_out = {
        "pipeline": pipeline,
        "args": args_dict,
        "overall": overall,
        "per_recording": per_rec,
        "segments": segment_results,
    }
    (out_dir / f"accuracy_report_{tag}.json").write_text(
        json.dumps(json_out, indent=2), encoding="utf-8"
    )

    # Markdown
    m = overall
    lines = [
        f"# Scoring report — {pipeline} pipeline (data_v4 unclipped)",
        "",
        f"**Segments:** {m['tp']+m['tn']+m['fp']+m['fn']}  "
        f"(ALARM={m['tp']+m['fn']}, CLEAR={m['tn']+m['fp']})",
        "",
        "## Overall",
        "",
        "| TP | TN | FP | FN | Accuracy | Precision | Recall | F1 |",
        "|---|---|---|---|---|---|---|---|",
        f"| {m['tp']} | {m['tn']} | {m['fp']} | {m['fn']} | "
        f"{m['accuracy']:.2f}% | {m['precision']:.2f}% | {m['recall']:.2f}% | {m['f1']:.4f} |",
        "",
        "## Per recording",
        "",
        "| Recording | Site | TP | TN | FP | FN | Rec | F1 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for rec_name, rd in sorted(per_rec.items()):
        rm = rd["metrics"]
        lines.append(
            f"| {rec_name} | {rd['site']} | {rm['tp']} | {rm['tn']} | "
            f"{rm['fp']} | {rm['fn']} | {rm['recall']:.1f}% | {rm['f1']:.3f} |"
        )

    lines += [
        "",
        "## Scoring parameters",
        "",
        f"- Pipeline: **{pipeline}**",
        f"- Dwell frames: {args_dict.get('dwell_frames')}",
        f"- Tolerance: ±{args_dict.get('tolerance')} s",
    ]
    if pipeline == "optflow":
        lines += [
            f"- flow_eps: {args_dict.get('flow_eps')}",
            f"- open_kernel: {args_dict.get('open_kernel')}",
        ]
    lines += [
        "",
        "## Scoring rules",
        "",
        "- **ALARM**: TP if any alarm interval overlaps "
        f"[event_start_s − {args_dict.get('tolerance')}, event_end_s + {args_dict.get('tolerance')}]",
        "- **CLEAR**: FP if any alarm interval overlaps [event_start_s, event_end_s]",
        "- Segments scored independently (overlapping windows double-count).",
    ]

    (out_dir / f"accuracy_report_{tag}.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nReport written to: {out_dir / f'accuracy_report_{tag}.md'}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pipeline", choices=["blob", "optflow", "both"],
                        default="both", help="Which pipeline(s) to score")
    parser.add_argument("--dwell-frames", type=int, default=None,
                        help="Dwell threshold in frames (default: 90 for blob, 120 for optflow)")
    parser.add_argument("--flow-eps", type=float, default=0.5,
                        help="Optical-flow: max px/frame counted as stationary (default 0.5)")
    parser.add_argument("--open-kernel", type=int, default=0,
                        help="Optical-flow: speckle-removal open kernel size (default 0 = off)")
    parser.add_argument("--tolerance", type=float, default=2.0,
                        help="Seconds of tolerance at each end of an ALARM event (default 2.0)")
    parser.add_argument("--workers", type=int, default=1,
                        help="Parallel worker processes (one per recording)")
    parser.add_argument("--output-dir", type=Path,
                        default=BASE / "results",
                        help="Directory for output reports (default: results/ next to this script)")
    parser.add_argument("--annotate", action="store_true",
                        help="Write annotated output videos to <output-dir>/annotated_<pipeline>/")
    args = parser.parse_args()

    # Validate zone files exist
    for site, zp in SITE_ZONE.items():
        if not zp.exists():
            sys.exit(f"ERROR: zone file not found: {zp}")

    segments = load_segments()
    print(f"Loaded {len(segments)} segments from CSV.")

    # Group segments by recording_file
    by_recording: dict[str, list[dict]] = defaultdict(list)
    for row in segments:
        by_recording[row["recording_file"].strip()].append(row)

    pipelines = ["blob", "optflow"] if args.pipeline == "both" else [args.pipeline]

    for pipeline in pipelines:
        dwell = args.dwell_frames if args.dwell_frames is not None else (90 if pipeline == "blob" else 120)
        print(f"\n{'='*60}")
        print(f"Pipeline: {pipeline}  dwell={dwell}  tol=±{args.tolerance}s")
        print(f"{'='*60}")

        args_dict = dict(
            pipeline=pipeline,
            dwell_frames=dwell,
            tolerance=args.tolerance,
            flow_eps=args.flow_eps,
            open_kernel=args.open_kernel,
        )

        # Build jobs: one per unique recording
        jobs = []
        for recording_file, rows in by_recording.items():
            site = rows[0]["site"].strip()
            zone_json = str(SITE_ZONE[site])
            jobs.append((recording_file, site, zone_json))

        annot_out_dir: str | None = None
        if args.annotate:
            annot_out_dir = str(args.output_dir / f"annotated_{pipeline}")
            Path(annot_out_dir).mkdir(parents=True, exist_ok=True)
            print(f"Annotated videos will be written to: {annot_out_dir}")

        print(f"Running pipeline on {len(jobs)} recordings with {args.workers} worker(s)...")

        alarm_map: dict[str, list[dict]] = {}
        completed = 0

        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(
                    run_recording,
                    rf, site, zone_json, pipeline,
                    dwell, args.flow_eps, args.open_kernel, annot_out_dir
                ): rf
                for rf, site, zone_json in jobs
            }
            for fut in as_completed(futures):
                rf = futures[fut]
                try:
                    _, intervals = fut.result()
                    alarm_map[rf] = intervals
                    completed += 1
                    n_alarms = len(intervals)
                    print(f"  [{completed}/{len(jobs)}] {rf}: {n_alarms} alarm interval(s)", flush=True)
                except Exception as exc:
                    print(f"  ERROR on {rf}: {exc}", flush=True)
                    alarm_map[rf] = []

        # Score each segment
        segment_results = []
        per_rec: dict[str, dict] = {}
        counters = defaultdict(int)  # overall TP/TN/FP/FN

        for recording_file, rows in by_recording.items():
            intervals = alarm_map.get(recording_file, [])
            site = rows[0]["site"].strip()
            rec_name = rows[0]["recording"].strip()
            rec_counts = defaultdict(int)

            for row in rows:
                result = score_segment(row, intervals, args.tolerance)
                counters[result] += 1
                rec_counts[result] += 1
                segment_results.append({
                    "segment_id": row["segment_id"],
                    "recording": rec_name,
                    "site": site,
                    "flag_recommended": row["flag_recommended"],
                    "event_start_s": row["event_start_s"],
                    "event_end_s": row["event_end_s"],
                    "result": result,
                })

            per_rec[rec_name] = {
                "site": site,
                "metrics": metrics(rec_counts["TP"], rec_counts["TN"],
                                   rec_counts["FP"], rec_counts["FN"]),
            }

        overall = metrics(counters["TP"], counters["TN"], counters["FP"], counters["FN"])

        # Print summary
        print(f"\n{'--- RESULTS ' + pipeline.upper() + ' ---':^50}")
        print(f"TP={overall['tp']}  TN={overall['tn']}  FP={overall['fp']}  FN={overall['fn']}")
        print(f"Accuracy={overall['accuracy']:.2f}%  Precision={overall['precision']:.2f}%  "
              f"Recall={overall['recall']:.2f}%  F1={overall['f1']:.4f}")

        write_report(args.output_dir, pipeline, segment_results, per_rec, overall, args_dict)

    print("\nDone.")


if __name__ == "__main__":
    main()
