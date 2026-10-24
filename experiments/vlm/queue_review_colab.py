"""E33b on a Colab GPU: Qwen3-VL (Hugging Face, full precision, bf16) on the queue-review items, three views:
  sep  the empty crossing + 3 frames as 4 separate images (E33's input)
  c3   the same 4 pictures as one 2x2 collage, tiles labelled EMPTY / t = ... s
  c8   one 3x3 collage: the empty crossing + 8 frames evenly spread over the item
Prompts are imported from queue_review.py. Runs ON the VM: /content/qr/ holds items.json and the image folders
(uploaded by run_queue_review_colab.sh); results go to /content/qr_out/<model>_<view>.jsonl (resumable: ids already
there are skipped).
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.argv = [sys.argv[0]]
sys.path.insert(0, "/content")
import queue_review as Q  # noqa: E402

MODEL = os.environ.get("VLM", "Qwen/Qwen3-VL-8B-Instruct")
TAG = MODEL.split("/")[-1].replace("-Instruct", "")
QR, OUT = Path("/content/qr"), Path("/content/qr_out")


def local(p):
    p = Path(p)
    return QR / p.parent.name / p.name


def main():
    OUT.mkdir(exist_ok=True)
    items = json.loads((QR / "items.json").read_text())
    proc = AutoProcessor.from_pretrained(MODEL)
    model = AutoModelForImageTextToText.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    for view in ("sep", "c3", "c8"):
        out = OUT / f"{TAG}_{view}.jsonl"
        done = {json.loads(x)["id"] for x in out.read_text().splitlines()} if out.exists() else set()
        with open(out, "a") as fo:
            for it in items:
                if it["id"] in done:
                    continue
                if view == "sep":
                    rel = [x - it["times"][0] for x in it["times"]]
                    text = Q.PROMPT.format(times=", ".join(f"{x:.0f} s" for x in rel)); imgs = [local(p) for p in it["images"]]
                else:
                    tt = it[f"collage_{view}_times"]
                    text = Q.COLLAGE_PROMPT.format(n=len(tt) + 1, m=len(tt), times=", ".join(f"{x:.1f} s" for x in tt))
                    imgs = [local(it[f"collage_{view}"])]
                msgs = [{"role": "user", "content": [{"type": "image", "image": Image.open(p).convert("RGB")} for p in imgs]
                         + [{"type": "text", "text": text}]}]
                inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                               return_tensors="pt").to("cuda")
                tic = time.perf_counter()
                with torch.no_grad():
                    gen = model.generate(**inp, max_new_tokens=250, do_sample=False)
                raw = proc.batch_decode(gen[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
                m = re.search(r"CATEGORY:\s*\**\s*([A-F])", raw)
                rec = {"id": it["id"], "category": m.group(1) if m else None, "seconds": round(time.perf_counter() - tic, 1),
                       "text": raw, "model": MODEL, "view": view}
                fo.write(json.dumps(rec) + "\n"); fo.flush()
        print(time.strftime("%H:%M:%S"), view, "done", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
