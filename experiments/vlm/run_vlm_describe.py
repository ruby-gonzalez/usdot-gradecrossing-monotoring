"""E22 (pilot): ask the VLM to *describe* the scene instead of choosing a label.

No class definitions, no JSON: the model describes the scene, each vehicle near the tracks (where it is relative to
the rails, whether it moves), whether any vehicle is on or right next to the tracks, and gives a 0-10 danger score
with a reason. Two inputs: the E9-A frames (6 raw frames, times in the prompt) and the single middle frame.

    .venv-vlm/bin/python experiments/vlm/run_vlm_describe.py --pilot
Outputs: data/vlm_runs/<model>/describe_pilot.jsonl and experiments/vlm/describe_pilot.md
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from run_vlm import DS, SCORED  # noqa: E402

RUN = ROOT / "data" / "vlm_runs" / "Qwen3-VL-8B-Instruct-4bit"

MULTI = """You are looking at {n} frames from a fixed traffic camera at a railway grade crossing, where a road crosses railway tracks. The frames are in time order and span {span:.0f} seconds (frame times: {times}).
Describe what you see, in plain words:
1. The scene: where the railway tracks are in the image and where the road crosses them.
2. Every vehicle near the tracks: what it is, where it is relative to the rails (on the rails, just before them, or past them), and whether it moves or stays in the same place across the frames.
3. Is any vehicle on the tracks, or stopped very close to them?
4. How dangerous is the situation if a train came now? Give a danger score from 0 (no danger) to 10 (a vehicle stuck on the tracks) and explain why.
End with a line of the form: DANGER SCORE: <0-10>"""

SINGLE = """You are looking at one frame from a fixed traffic camera at a railway grade crossing, where a road crosses railway tracks.
Describe what you see, in plain words:
1. The scene: where the railway tracks are in the image and where the road crosses them.
2. Every vehicle near the tracks: what it is and where it is relative to the rails (on the rails, just before them, or past them).
3. Is any vehicle on the tracks, or very close to them?
4. How dangerous is the situation if a train came now? Give a danger score from 0 (no danger) to 10 (a vehicle stuck on the tracks) and explain why.
End with a line of the form: DANGER SCORE: <0-10>"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--model", default="mlx-community/Qwen3-VL-8B-Instruct-4bit")
    args = ap.parse_args()
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    rows = [r for r in csv.DictReader(open(DS / "annotations" / "segments.csv")) if r["sublabel"] in SCORED]
    rng = np.random.default_rng(1); pick = []                      # same 12 clips as the E21 pilot
    for c in ("on_track", "too_close", "safe"):
        g = [r for r in rows if SCORED[r["sublabel"]] == c]
        pick += [g[i] for i in rng.choice(len(g), 4, replace=False)]
    e9 = {}
    for line in (RUN / "results.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["condition"] == "A":
            e9[r["segment_id"]] = r["frame_times"]
    model, processor = load(args.model)
    out = RUN / "describe_pilot.jsonl"
    res = []
    with open(out, "w") as f:
        for row in pick:
            sid = row["segment_id"]; times = e9[sid]
            frames = [str(RUN / "frames" / "A" / sid / f"{k}.jpg") for k in range(len(times))]
            for mode in ("multi", "single"):
                if mode == "multi":
                    imgs = frames
                    text = MULTI.format(n=len(imgs), span=times[-1] - times[0], times=", ".join(f"{t:.1f}s" for t in times))
                else:
                    imgs = [frames[len(frames) // 2]]
                    text = SINGLE
                formatted = apply_chat_template(processor, model.config, text, num_images=len(imgs))
                tic = time.perf_counter()
                gen = generate(model, processor, formatted, image=imgs, max_tokens=1000, temperature=0.0, verbose=False)
                raw = gen.text if hasattr(gen, "text") else str(gen)
                m = re.search(r"DANGER SCORE:\s*(\d+)", raw)
                r = {"segment_id": sid, "mode": mode, "truth": SCORED[row["sublabel"]], "sublabel": row["sublabel"],
                     "note": row["reviewer_note"], "recording": row["recording"], "lighting": row["lighting"],
                     "score": int(m.group(1)) if m else None, "seconds": round(time.perf_counter() - tic, 1), "text": raw.strip(),
                     "images": imgs}
                f.write(json.dumps(r) + "\n"); f.flush(); res.append(r)
                print(f"{sid} {mode}: truth {r['truth']}, danger score {r['score']} ({r['seconds']} s)", flush=True)
    L = ["# E22 pilot: the VLM describes the scene (Qwen3-VL-8B, local)", "",
         "Prompt: describe the scene, the vehicles near the tracks, whether any is on or right next to the tracks, and a danger "
         "score 0-10. No labels or definitions. 'multi' = the 6 E9 frames with their times; 'single' = the middle frame.", ""]
    for sid in dict.fromkeys(r["segment_id"] for r in res):
        g = [r for r in res if r["segment_id"] == sid]
        L += [f"## {sid} | truth: **{g[0]['truth']}** ({g[0]['sublabel']}, {g[0]['lighting']})", ""]
        if g[0]["note"]:
            L += [f"Reviewer note: *{g[0]['note']}*", ""]
        L += [f"![frame]({Path(g[0]['images'][len(g[0]['images']) // 2]).relative_to(ROOT)})", ""] if False else []
        for r in g:
            L += [f"**{r['mode']}** (danger score {r['score']}):", "", "> " + r["text"].replace("\n", "\n> "), ""]
    (HERE / "describe_pilot.md").write_text("\n".join(L) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
