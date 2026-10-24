"""E37: train a fast wheel detector (YOLO11) from Open Images V7, on a Colab GPU.

Runs ON the Colab VM (started detached by run_colab.sh; log in /content/wheels_train.log):
  1. Open Images V7 boxable classes "Wheel" and "Tire" -> one class "wheel"
  2. train images: up to N_TRAIN with >= 1 such box; validation: up to N_VAL from the official validation split.
     Images with any group-of box (several wheels in one box) or depictions (drawings) of these classes are left out.
     Open Images boxes are not exhaustive, so some wheels are unlabelled (noise in the negatives).
  3. YOLO11s (COCO-pretrained), 640 px; best.pt and results.csv to /content/out/
  4. if /content/crops.part.* exist (fix4_wheels.py crops, uploaded in 16 MB parts): run the trained detector on them
     -> /content/detections_yolo.json (same format as the Grounding DINO detections)
The Colab VM can be reclaimed soon after the job ends (no background execution on Google AI Pro): the driver
(run_colab.sh) downloads the weights and outputs while the job is still running.
"""

from __future__ import annotations

import io
import os
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image

N_TRAIN, N_VAL = int(os.environ.get("N_TRAIN", 12000)), int(os.environ.get("N_VAL", 1000))
EPOCHS, MODEL = int(os.environ.get("EPOCHS", 40)), os.environ.get("MODEL", "yolo11s.pt")
ROOT = Path("/content/oi_wheels"); OUT = Path("/content/out")
GS = "https://storage.googleapis.com/openimages"
CSV = {"classes": f"{GS}/v7/oidv7-class-descriptions-boxable.csv",
       "train": f"{GS}/v6/oidv6-train-annotations-bbox.csv",
       "validation": f"{GS}/v5/validation-annotations-bbox.csv"}
IMG = "https://s3.amazonaws.com/open-images-dataset/{split}/{id}.jpg"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fetch(url, path):
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    return path


def boxes(split, mids):
    p = fetch(CSV[split], ROOT / f"{split}-bbox.csv")
    keep = []
    for ch in pd.read_csv(p, chunksize=2_000_000, usecols=["ImageID", "LabelName", "XMin", "XMax", "YMin", "YMax", "IsGroupOf", "IsDepiction"]):
        keep.append(ch[ch.LabelName.isin(mids)])
    df = pd.concat(keep)
    bad = set(df[(df.IsGroupOf == 1) | (df.IsDepiction == 1)].ImageID)
    return df[~df.ImageID.isin(bad)]


def download(split, ids, df, sub):
    (ROOT / sub / "images").mkdir(parents=True, exist_ok=True); (ROOT / sub / "labels").mkdir(parents=True, exist_ok=True)
    g = df.groupby("ImageID")

    def one(i):
        ip = ROOT / sub / "images" / f"{i}.jpg"
        try:
            if not ip.exists():
                data = urllib.request.urlopen(IMG.format(split=split, id=i), timeout=30).read()
                im = Image.open(io.BytesIO(data)).convert("RGB")
                im.thumbnail((1024, 1024)); im.save(ip, quality=90)
            rows = g.get_group(i)
            with open(ROOT / sub / "labels" / f"{i}.txt", "w") as f:
                for r in rows.itertuples():
                    cx, cy, w, h = (r.XMin + r.XMax) / 2, (r.YMin + r.YMax) / 2, r.XMax - r.XMin, r.YMax - r.YMin
                    f.write(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
            return True
        except Exception:
            return False
    with ThreadPoolExecutor(64) as ex:
        ok = sum(ex.map(one, ids))
    log(sub, ok, "of", len(ids), "images")


def main():
    ROOT.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    cls = pd.read_csv(fetch(CSV["classes"], ROOT / "classes.csv"))
    cls.columns = ["LabelName", "DisplayName"]
    mids = set(cls[cls.DisplayName.isin(["Wheel", "Tire"])].LabelName)
    log("classes", cls[cls.LabelName.isin(mids)].values.tolist())
    random.seed(0)
    for split, sub, n in (("validation", "val", N_VAL), ("train", "train", N_TRAIN)):
        df = boxes(split, mids)
        ids = sorted(set(df.ImageID)); random.shuffle(ids); ids = ids[:n]
        log(split, len(set(df.ImageID)), "images with wheel/tire boxes; using", len(ids), f"({len(df[df.ImageID.isin(ids)])} boxes)")
        download(split, ids, df[df.ImageID.isin(ids)], sub)
    (ROOT / "data.yaml").write_text(f"path: {ROOT}\ntrain: train/images\nval: val/images\nnames:\n  0: wheel\n")
    from ultralytics import YOLO
    resume = Path("/content/resume_last.pt")
    if resume.exists():                       # a previous VM was reclaimed: continue from its last checkpoint
        log("RESUMING from", resume)
        w = OUT / "yolo_wheels" / "weights"; w.mkdir(parents=True, exist_ok=True)
        (w / "last.pt").write_bytes(resume.read_bytes())
        YOLO(str(w / "last.pt")).train(resume=True)
    else:
        YOLO(MODEL).train(data=str(ROOT / "data.yaml"), epochs=EPOCHS, imgsz=640, batch=64, workers=8, cos_lr=True,
                          patience=12, project=str(OUT), name="yolo_wheels", exist_ok=True, plots=True, save_period=1)
    log("TRAINING DONE")
    infer(OUT / "yolo_wheels" / "weights" / "best.pt")


def infer(weights):
    import glob
    import json
    import zipfile
    parts = sorted(glob.glob("/content/crops.part.*"))
    if not parts:
        return
    with open("/content/crops.zip", "wb") as fo:
        for p in parts:
            fo.write(open(p, "rb").read())
    z = zipfile.ZipFile("/content/crops.zip"); z.extractall("/content/crops")
    names = sorted(n for n in z.namelist() if n.endswith(".jpg"))
    from ultralytics import YOLO
    m = YOLO(str(weights)); out, tic = {}, time.time()
    for i in range(0, len(names), 64):
        rs = m.predict([f"/content/crops/{n}" for n in names[i:i + 64]], imgsz=640, conf=0.05, verbose=False)
        for n, r in zip(names[i:i + 64], rs):
            out[n] = [[round(v, 1) for v in b] + [round(float(c), 3), "wheel"] for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
    json.dump(out, open("/content/detections_yolo.json", "w"))
    log("INFERENCE DONE", len(out), f"{time.time() - tic:.0f} s")


if __name__ == "__main__":
    main()
