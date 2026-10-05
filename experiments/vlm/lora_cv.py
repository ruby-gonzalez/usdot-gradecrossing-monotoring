"""E12: LoRA fine-tuning of the VLM with held-out testing.

Splits (no clip is ever tested by a model that saw its recording):
  cv5   5 folds grouped by recording (each fold tests ~1/5 of the 23 recordings)
  site  train on one site, test on the other (2 folds)
Input: the exact 6 frames of E9 (condition A = raw, or B = zone highlighted) and the E9 prompt, with the
reply reduced to {"label": ...}. Fixed hyper-parameters for every fold, chosen before any test result:
LoRA rank 8, alpha 16, learning rate 1e-4, 2 epochs, batch 1, loss on the answer only.

    .venv-vlm/bin/python experiments/vlm/lora_cv.py --frames-variant B --split cv5 [--folds 0 1] [--iters N]
Outputs: data/lora/<variant>_<split>/fold<k>/{train/train.jsonl, adapters/, predictions.jsonl}
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from run_vlm import DS, INTRO, ROI_NOTE, SCORED, TASK  # noqa: E402

MODEL = "mlx-community/Qwen3-VL-8B-Instruct-4bit"
FRAMES = ROOT / "data" / "vlm_runs" / "Qwen3-VL-8B-Instruct-4bit" / "frames"
REPLY = 'Reply with JSON only, no other text:\n{"label": "on_track" | "too_close" | "safe"}'


GRID_INTRO = ("You are monitoring a fixed traffic camera at a railway grade crossing, where a road crosses railway "
              "tracks. You are given ONE image that tiles {n} frames from one video segment in a 3x2 grid, in time "
              "order left-to-right then top-to-bottom, spanning {span:.0f} seconds (frame times: {times}).")


def question(variant: str, times: list[float], grid: bool = False) -> str:
    task = TASK.split("Reply with JSON only")[0].rstrip() + "\n" + REPLY
    head = (GRID_INTRO if grid else INTRO).format(n=len(times), span=times[-1] - times[0],
                                                  times=", ".join(f"{t:.1f}s" for t in times))
    return f"{head}\n{ROI_NOTE}\n\n{task}" if variant == "B" else f"{head}\n\n{task}"


def examples(variant: str, grid: bool = False) -> list[dict]:
    e9 = {}
    for line in (FRAMES.parent / "results.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["condition"] == variant:
            e9[r["segment_id"]] = r["frame_times"]
    out = []
    for row in csv.DictReader(open(DS / "annotations" / "segments.csv")):
        if row["sublabel"] not in SCORED or row["segment_id"] not in e9:
            continue
        times = e9[row["segment_id"]]
        out.append({"segment_id": row["segment_id"], "recording": row["recording"], "site": row["site"],
                    "label": SCORED[row["sublabel"]],
                    "images": [str(FRAMES / variant / row["segment_id"] / f"{k}.jpg") for k in range(len(times))],
                    "question": question(variant, times, grid)})
    return out


def folds(ex: list[dict], split: str) -> list[tuple[str, set]]:
    """[(fold name, set of TEST recordings)]"""
    if split == "site":
        return [(f"test_{s}", {e["recording"] for e in ex if e["site"] == s}) for s in ("10th", "bicentennial")]
    counts: dict[str, int] = {}
    for e in ex:
        counts[e["recording"]] = counts.get(e["recording"], 0) + 1
    groups: list[set] = [set() for _ in range(5)]
    sizes = [0] * 5
    for rec, n in sorted(counts.items(), key=lambda kv: -kv[1]):      # greedy balance by clip count
        k = sizes.index(min(sizes)); groups[k].add(rec); sizes[k] += n
    return [(f"fold{k}", g) for k, g in enumerate(groups)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-variant", choices=["A", "B"], default="B")
    ap.add_argument("--split", choices=["cv5", "site"], default="cv5")
    ap.add_argument("--folds", nargs="*", type=int)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--iters", type=int, help="override epochs (smoke tests)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--resize", nargs=2, type=int, help="train/test image size W H (memory)")
    ap.add_argument("--grid", action="store_true", help="tile the 6 frames into one 3x2 grid image (960x360)")
    ap.add_argument("--zero-shot", action="store_true", help="no training: predict each test fold with the base model")
    args = ap.parse_args()

    ex = examples(args.frames_variant, args.grid)
    if args.grid:                                     # one 960x360 image per clip (vision memory)
        import cv2
        import numpy as np
        gdir = ROOT / "data" / "lora" / "grids"
        for e in ex:
            q = gdir / args.frames_variant / f"{e['segment_id']}.jpg"
            if not q.exists():
                q.parent.mkdir(parents=True, exist_ok=True)
                tiles = [cv2.resize(cv2.imread(p), (320, 180), interpolation=cv2.INTER_AREA) for p in e["images"]]
                while len(tiles) < 6:
                    tiles.append(np.zeros_like(tiles[0]))
                cv2.imwrite(str(q), np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:6])]), [cv2.IMWRITE_JPEG_QUALITY, 92])
            e["images"] = [str(q)]
    if args.resize:                                   # smaller copies of the E9 frames (GPU memory)
        import cv2
        rdir = ROOT / "data" / "lora" / f"frames_{args.resize[0]}x{args.resize[1]}"
        for e in ex:
            new = []
            for p in e["images"]:
                q = rdir / Path(p).relative_to(FRAMES)
                if not q.exists():
                    q.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(q), cv2.resize(cv2.imread(p), tuple(args.resize), interpolation=cv2.INTER_AREA),
                                [cv2.IMWRITE_JPEG_QUALITY, 92])
                new.append(str(q))
            e["images"] = new
    tag = args.model.split("/")[-1].replace("-Instruct-4bit", "") + (f"_{args.resize[0]}x{args.resize[1]}" if args.resize else "") + ("_grid" if args.grid else "")
    base = ROOT / "data" / "lora" / tag / f"{args.frames_variant}_{args.split}"
    all_folds = folds(ex, args.split)
    (base).mkdir(parents=True, exist_ok=True)
    (base / "folds.json").write_text(json.dumps({n: sorted(g) for n, g in all_folds}, indent=1))
    for k, (name, test_recs) in enumerate(all_folds):
        if args.folds is not None and k not in args.folds:
            continue
        fdir = base / name
        train = [e for e in ex if e["recording"] not in test_recs]
        test = [e for e in ex if e["recording"] in test_recs]
        (fdir / "train").mkdir(parents=True, exist_ok=True)
        with open(fdir / "train" / "train.jsonl", "w") as f:
            for e in train:
                f.write(json.dumps({"images": e["images"], "question": e["question"],
                                    "answer": json.dumps({"label": e["label"]})}) + "\n")
        adapters = fdir / "adapters"
        if args.zero_shot:
            predict(fdir, None, test, args.model, out_name="predictions_zeroshot.jsonl")
            continue
        if not (adapters / "adapters.safetensors").exists():
            cmd = [sys.executable, "-m", "mlx_vlm.lora", "--model-path", args.model, "--dataset", str(fdir / "train"),
                   "--split", "train", "--batch-size", "1", "--learning-rate", str(args.lr),
                   "--lora-rank", str(args.rank), "--lora-alpha", str(2 * args.rank), "--lora-dropout", "0.05",
                   "--grad-checkpoint", "--train-on-completions", "--steps-per-report", "20",
                   "--steps-per-save", "100000", "--output-path", str(adapters)]
            cmd += ["--iters", str(args.iters)] if args.iters else ["--epochs", str(args.epochs)]
            tic = time.perf_counter()
            print(f"[{name}] training on {len(train)} clips ({len({e['recording'] for e in train})} recordings)", flush=True)
            with open(fdir / "train.log", "w") as log:
                subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
            print(f"[{name}] trained in {time.perf_counter() - tic:.0f} s", flush=True)
        predict(fdir, adapters, test, args.model, args.resize)
    return 0


def predict(fdir: Path, adapters: Path | None, test: list[dict], model_name: str = MODEL, resize=None,
            out_name: str = "predictions.jsonl") -> None:
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    import re
    out = fdir / out_name
    done = {json.loads(l)["segment_id"] for l in out.read_text().splitlines()} if out.exists() else set()
    model, processor = load(model_name, adapter_path=str(adapters) if adapters else None)
    with open(out, "a") as f:
        for e in test:
            if e["segment_id"] in done:
                continue
            prompt = apply_chat_template(processor, model.config, e["question"], num_images=len(e["images"]))
            gen = generate(model, processor, prompt, image=e["images"], max_tokens=30, temperature=0.0, verbose=False)
            raw = gen.text if hasattr(gen, "text") else str(gen)
            m = re.search(r'"label"\s*:\s*"(\w+)"', raw)
            lab = m.group(1) if m and m.group(1) in ("on_track", "too_close", "safe") else None
            f.write(json.dumps({"segment_id": e["segment_id"], "recording": e["recording"], "site": e["site"],
                                "truth": e["label"], "label": lab, "raw": raw}) + "\n")
    print(f"[{fdir.name}] {out_name}: {len(test)} test clips", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
