"""Track 2: automatic occupancy truth for all 23 recordings, one frame per second, from two independent models.

  YOLO11s-seg (instance masks, COCO)  and  SegFormer-B4 (semantic, ADE20k; person / vehicle / box classes)
Each gives the number of object pixels inside the area (rail zone + too-close areas) on the 960x540 frame;
occupied = >= 50 pixels (the rule checked on the 600 hand-labelled seconds: both models ~0.99 recall/precision).

    .venv-vjepa/bin/python experiments/occupancy/auto_gt.py            # both models, all recordings (resumable)
Writes data/occupancy_auto/<recording>.json: {"t": [...], "yolo_px": [...], "segf_px": [...]}
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.argv_saved = list(sys.argv); sys.argv = [sys.argv[0]]
sys.path.insert(0, str(HERE))
import seg_models as S  # noqa: E402

OUT = ROOT / "data" / "occupancy_auto"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    recs = [r.strip() for r in open(ROOT / "data" / "gael_eval" / "recordings.txt") if r.strip()]
    yolo = S.Ultra("yolo11s-seg")
    segf = S.SegFormer("nvidia/segformer-b4-finetuned-ade-512-512", S.ADE)
    for rec in recs:
        out = OUT / f"{rec}.json"
        if out.exists():
            continue
        area = S.area_masks(rec)
        site, name = rec.split("_", 1)
        cap = cv2.VideoCapture(str(ROOT / "data" / "railwayvids" / site / "unclipped" / f"{name}.MP4"))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        want = {int(round(t * fps)): t for t in range(int(n / fps))}
        res = {"t": [], "yolo_px": [], "segf_px": []}
        k, tic = 0, time.perf_counter()
        while True:
            if not cap.grab():
                break
            if k in want:
                ok, f = cap.retrieve()
                if ok:
                    img = cv2.resize(f, (960, 540), interpolation=cv2.INTER_AREA)
                    res["t"].append(want[k]); res["yolo_px"].append(yolo(img, area)); res["segf_px"].append(segf(img, area))
            k += 1
        out.write_text(json.dumps(res))
        y = np.array(res["yolo_px"]) >= 50; s = np.array(res["segf_px"]) >= 50
        print(f"{rec}: {len(y)} s in {time.perf_counter() - tic:.0f} s | occupied yolo {y.mean():.0%} segformer {s.mean():.0%} | "
              f"disagree {np.mean(y != s):.1%}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
