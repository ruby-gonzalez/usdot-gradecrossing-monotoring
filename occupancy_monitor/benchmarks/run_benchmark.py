"""Run every clip under every configuration variant and score it.

    python benchmarks/run_benchmark.py                 # all variants
    python benchmarks/run_benchmark.py occupancy_only  # one variant
    python benchmarks/run_benchmark.py --videos        # also write annotated videos

Outputs go to outputs/benchmark/<variant>/<clip>/ and a results table to
outputs/benchmark/results.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from crossing_monitor.cli import run_video  # noqa: E402
from crossing_monitor.config import MonitorConfig  # noqa: E402
from crossing_monitor.evaluate import aggregate, format_table, score_video  # noqa: E402
from crossing_monitor.zone import load_polygon  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("variants", nargs="*")
    ap.add_argument("--manifest", type=Path, default=HERE / "clips.yaml")
    ap.add_argument("--clips-dir", type=Path, default=ROOT.parent / "data" / "clips")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "benchmark")
    ap.add_argument("--videos", action="store_true", help="write annotated videos")
    args = ap.parse_args()

    manifest = yaml.safe_load(args.manifest.read_text())
    variants = manifest["variants"]
    chosen = args.variants or list(variants)
    report = ["# Benchmark results", ""]
    for name in chosen:
        overrides = json.loads(json.dumps(variants[name] or {}))
        weights = overrides.get("detector", {}).get("weights")
        if weights:
            overrides["detector"]["weights"] = str((ROOT / weights).resolve()) if not Path(weights).is_absolute() else weights
        results = []
        for clip in manifest["clips"]:
            cid = clip["id"]
            clip_over = json.loads(json.dumps(overrides))
            if "bootstrap_seconds" in clip:
                clip_over.setdefault("reference", {})["bootstrap_seconds"] = clip["bootstrap_seconds"]
            cfg = MonitorConfig.load(overrides=clip_over)
            out = args.out / name / cid
            summary = run_video(args.clips_dir / f"{cid}.mp4", load_polygon(ROOT / "zones" / f"{cid}.json"),
                                out, cfg, write_video=args.videos)
            r = score_video(out / "events.jsonl", ROOT / "ground_truth" / f"{cid}.json",
                            duration=summary["video_seconds"])
            r["processing_fps"] = summary["processing_fps"]
            results.append(r)
            print(f"[{name}] {cid}: {len(summary['events'])} events, {r['false_alarm_count']} FA, "
                  f"{r['detected']}/{r['positives']} detected, {summary['processing_fps']} fps", flush=True)
        summ = aggregate(results)
        summ["min_processing_fps"] = min(r["processing_fps"] for r in results)
        table = format_table(results, summ)
        print(f"\n== {name}\n{table}\n")
        (args.out / name / "results.json").write_text(json.dumps({"summary": summ, "videos": results}, indent=2))
        fa_by_cause: dict[str, int] = {}
        for r in results:
            for fa in r["false_alarms"]:
                key = fa["negative"] or "unlabelled"
                fa_by_cause[key] = fa_by_cause.get(key, 0) + 1
        report += [f"## {name}", "", "```", table, "```",
                   f"False alarms by labelled situation: {fa_by_cause or 'none'}",
                   f"Slowest clip processing speed: {summ['min_processing_fps']} fps", ""]
    (args.out / "results.md").write_text("\n".join(report) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
