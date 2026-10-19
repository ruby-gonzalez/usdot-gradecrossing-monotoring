"""Track 2: segmentation models as crossing-occupancy detectors, on the 600 hand-labelled frames.

For every frame (960x540, the image the labeller saw) each method gives the number of "object" pixels inside the area
(rail zone + too-close areas); occupied = at least 50 pixels (the rule used for YOLO11m-seg), plus threshold-free AUC.

  yolo11{n,s,m,x}-seg      instance masks, any COCO class
  yolo11n+sam2.1 / +mobilesam   YOLO11n boxes refined into masks by SAM 2.1-B / MobileSAM (box prompts)
  gdino+sam2.1             Grounding DINO tiny (text: vehicle, car, truck, bus, person, bicycle, motorcycle, box, debris) -> SAM 2.1-B
  segformer-cityscapes     SegFormer-B2 (Cityscapes) semantic: person, rider, car, truck, bus, train, motorcycle, bicycle
  segformer-ade            SegFormer-B4 (ADE20k) semantic: person, car, truck, bus, van, minibike, bicycle, box, ...
  m2f-things               Mask2Former Swin-S (COCO panoptic): pixels of "thing" classes
  m2f-not-ground           Mask2Former: pixels that are NOT ground-like stuff (road, railroad, pavement, gravel, dirt, ...)
                           -> class-agnostic: any object counts

    .venv-vjepa/bin/python experiments/occupancy/seg_models.py [--methods ...] [--limit 5]
Writes data/occupancy_gt/seg_models_cache.json and experiments/occupancy/seg_models_results.md
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

try:
    import certifi
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
except ImportError:
    pass

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.argv_saved = list(sys.argv); sys.argv = [sys.argv[0]]
sys.path.insert(0, str(HERE))
import eval_occupancy as E  # noqa: E402

GT = ROOT / "data" / "occupancy_gt"
CACHE = GT / "seg_models_cache.json"
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
WEIGHTS = ROOT / "weights"
CITY = {"person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle"}
ADE = {"person", "car", "truck", "bus", "van", "minibike", "bicycle", "box", "bag", "animal", "pot", "barrel", "basket", "trade name"}
GROUND = ("road", "railroad", "pavement", "gravel", "dirt", "sand", "grass", "playingfield", "floor", "platform", "snow",
          "mud", "ground", "pavement-merged", "dirt-merged", "grass-merged", "floor-other-merged", "rug")


def area_masks(rec):
    m = E.area_mask(rec)
    return cv2.resize(m, (960, 540), interpolation=cv2.INTER_NEAREST) > 0


class Ultra:
    def __init__(self, name):
        from ultralytics import YOLO
        p = WEIGHTS / f"{name}.pt"
        self.m = YOLO(str(p) if p.exists() else f"{name}.pt")

    def __call__(self, img, area):
        out = self.m.predict(img, imgsz=960, conf=0.25, verbose=False, retina_masks=True, device=DEV)[0]
        if out.masks is None:
            return 0
        mk = out.masks.data.cpu().numpy() > 0.5
        return int((mk.any(0) & area).sum())


class BoxSAM:
    """Boxes (YOLO11n or Grounding DINO) -> SAM masks."""

    def __init__(self, sam_name, boxes="yolo"):
        from ultralytics import SAM, YOLO
        self.sam = SAM(str(WEIGHTS / sam_name) if (WEIGHTS / sam_name).exists() else sam_name)
        self.boxes = boxes
        if boxes == "yolo":
            self.det = YOLO(str(WEIGHTS / "yolo11n.pt"))
        else:
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
            self.proc = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny")
            self.det = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-tiny").to(DEV).eval()

    def get_boxes(self, img):
        if self.boxes == "yolo":
            r = self.det.predict(img, imgsz=960, conf=0.25, verbose=False, device=DEV)[0]
            return r.boxes.xyxy.cpu().numpy().tolist()
        from PIL import Image
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        text = "vehicle. car. truck. bus. person. bicycle. motorcycle. box. debris."
        inp = self.proc(images=pil, text=text, return_tensors="pt").to(DEV)
        with torch.no_grad():
            out = self.det(**inp)
        res = self.proc.post_process_grounded_object_detection(out, inp.input_ids, threshold=0.3, text_threshold=0.25,
                                                               target_sizes=[pil.size[::-1]])[0]
        b = res["boxes"].cpu().numpy()
        keep = ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])) < 0.5 * img.shape[0] * img.shape[1]   # drop "whole scene" boxes
        return b[keep].tolist()

    def __call__(self, img, area):
        boxes = self.get_boxes(img)
        if not boxes:
            return 0
        r = self.sam(img, bboxes=boxes, verbose=False, device=DEV)[0]
        if r.masks is None:
            return 0
        mk = r.masks.data.cpu().numpy() > 0.5
        if mk.shape[1:] != area.shape:
            mk = np.stack([cv2.resize(m.astype(np.uint8), area.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0 for m in mk])
        return int((mk.any(0) & area).sum())


class SegFormer:
    def __init__(self, name, keep):
        from transformers import AutoImageProcessor, SegformerForSemanticSegmentation
        self.proc = AutoImageProcessor.from_pretrained(name)
        self.m = SegformerForSemanticSegmentation.from_pretrained(name).to(DEV).eval()
        lab = self.m.config.id2label
        self.ids = [int(i) for i, n in lab.items() if any(n.split(",")[0].strip() == k for k in keep)]

    def __call__(self, img, area):
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        inp = self.proc(images=rgb, return_tensors="pt").to(DEV)
        with torch.no_grad():
            logits = self.m(**inp).logits
        seg = torch.nn.functional.interpolate(logits, size=img.shape[:2], mode="bilinear", align_corners=False).argmax(1)[0].cpu().numpy()
        return int((np.isin(seg, self.ids) & area).sum())


class M2F:
    def __init__(self, mode):
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
        name = "facebook/mask2former-swin-small-coco-panoptic"
        self.proc = AutoImageProcessor.from_pretrained(name)
        self.m = Mask2FormerForUniversalSegmentation.from_pretrained(name).to(DEV).eval()
        self.mode = mode
        lab = self.m.config.id2label
        self.thing = {i for i in lab if i < 80}                       # COCO panoptic: ids 0-79 are things
        self.ground = {i for i, n in lab.items() if any(n == g or n == f"{g}-merged" or n == f"{g}-other-merged" for g in GROUND)}

    def __call__(self, img, area):
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        inp = self.proc(images=rgb, return_tensors="pt").to(DEV)
        with torch.no_grad():
            out = self.m(**inp)
        res = self.proc.post_process_panoptic_segmentation(out, target_sizes=[img.shape[:2]], label_ids_to_fuse=set())[0]
        seg = res["segmentation"].cpu().numpy(); info = {s["id"]: s["label_id"] for s in res["segments_info"]}
        cls = np.vectorize(lambda v: info.get(int(v), -1))(seg) if info else np.full(seg.shape, -1)
        if self.mode == "things":
            return int((np.isin(cls, list(self.thing)) & area).sum())
        return int((~np.isin(cls, list(self.ground)) & (cls >= 0) & area).sum())


def build(name):
    if name.startswith("yolo11") and name.endswith("-seg"):
        return Ultra(name)
    return {"yolo11n+sam2.1": lambda: BoxSAM("sam2.1_b.pt"), "yolo11n+mobilesam": lambda: BoxSAM("mobile_sam.pt"),
            "gdino+sam2.1": lambda: BoxSAM("sam2.1_b.pt", boxes="gdino"),
            "segformer-cityscapes": lambda: SegFormer("nvidia/segformer-b2-finetuned-cityscapes-1024-1024", CITY),
            "segformer-ade": lambda: SegFormer("nvidia/segformer-b4-finetuned-ade-512-512", ADE),
            "m2f-things": lambda: M2F("things"), "m2f-not-ground": lambda: M2F("not-ground")}[name]()


ALL = ["yolo11n-seg", "yolo11s-seg", "yolo11m-seg", "yolo11x-seg", "yolo11n+sam2.1", "yolo11n+mobilesam", "gdino+sam2.1",
       "segformer-cityscapes", "segformer-ade", "m2f-things", "m2f-not-ground"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="*", default=ALL)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args(sys.argv_saved[1:])
    labels = {x["id"]: x["label"] for x in json.load(open(ROOT / "data" / "occupancy_labels.json"))["labels"]}
    items = [x for x in json.load(open(GT / "items.json")) if labels.get(x["id"]) in ("occupied", "clear")]
    if args.limit:
        items = items[:: max(1, len(items) // args.limit)][: args.limit]
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    areas = {r: area_masks(r) for r in {x["recording"] for x in items}}
    for name in args.methods:
        c = cache.setdefault(name, {"px": {}, "ms": []})
        todo = [x for x in items if x["id"] not in c["px"]]
        if not todo:
            continue
        model = build(name)
        for k, x in enumerate(todo):
            img = cv2.imread(str(GT / x["raw"]))
            tic = time.perf_counter()
            c["px"][x["id"]] = model(img, areas[x["recording"]])
            c["ms"].append(1000 * (time.perf_counter() - tic))
            if (k + 1) % 100 == 0:
                print(f"{name}: {k + 1}/{len(todo)}", flush=True)
                CACHE.write_text(json.dumps(cache))
        CACHE.write_text(json.dumps(cache))
        print(f"{name}: done, {np.median(c['ms'][5:] or c['ms']):.0f} ms/frame", flush=True)
        del model
        if DEV == "mps":
            torch.mps.empty_cache()
    if args.limit:
        return 0
    evaluate(items, labels, cache)
    return 0


def evaluate(items, labels, cache):
    y = np.array([labels[x["id"]] == "occupied" for x in items])
    site = np.array([x["recording"].split("_")[0] for x in items])
    recs = sorted({x["recording"] for x in items})
    order = sorted(range(len(items)), key=lambda i: (items[i]["recording"], items[i]["t"]))

    def alerts(flag):
        out = np.zeros(len(items), bool)
        for r in recs:
            ii = [i for i in order if items[i]["recording"] == r]
            out[ii] = E.alert_seq([items[i]["t"] for i in ii], np.asarray(flag)[ii])
        return out
    ya = alerts(y)

    def am(pa):
        eps = []
        for r in recs:
            ii = [i for i in order if items[i]["recording"] == r]; run = []
            for i in ii + [None]:
                if i is not None and ya[i]:
                    run.append(i); continue
                if run:
                    eps.append(any(pa[k] for k in run)); run = []
        return (ya & pa).sum() / max(1, ya.sum()), (~ya & pa).sum() / max(1, (~ya).sum()), np.mean(eps)
    L = ["# Track 2: segmentation models as occupancy detectors (600 hand-labelled frames)", "",
         f"{len(items)} labelled seconds (occupied {y.sum()}, clear {(~y).sum()}). Occupied = at least 50 object pixels inside the area "
         "(rail zone + too-close areas) on the 960x540 frame. 'Best threshold' is chosen on these labels (optimistic); 'cross-site' "
         "= the pixel threshold that keeps frame recall >= 0.95 on one crossing, applied to the other.", "",
         "| Method | Frame recall | Frame precision | Clear seconds flagged | Alert time covered | False alert time | Alert episodes | AUC | Cross-site recall / clear flagged (10th->bic; bic->10th) | ms per frame (M4 Pro GPU) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for name in [n for n in ALL if n in cache]:
        px = np.array([cache[name]["px"].get(x["id"], np.nan) for x in items], float)
        if np.isnan(px).any():
            continue
        f = px >= 50
        fm = E.frame_metrics(y, f); tr, fa, ep = am(alerts(f))
        try:
            auc = roc_auc_score(y, px)
        except ValueError:
            auc = float("nan")
        cross = []
        for a, b in (("10th", "bicentennial"), ("bicentennial", "10th")):
            th = np.quantile(px[(site == a) & y], 0.05)
            cm = E.frame_metrics(y[site == b], px[site == b] >= max(th, 1))
            cross.append(f"{cm['recall']:.2f} / {cm['clear_flagged']:.0%}")
        ms = cache[name]["ms"]
        L.append(f"| {name} | {fm['recall']:.2f} | {fm['precision']:.2f} | {fm['clear_flagged']:.0%} | {tr:.0%} | {fa:.0%} | {ep:.0%} | "
                 f"{auc:.2f} | {cross[0]}; {cross[1]} | {np.median(ms[5:] or ms):.0f} |")
    text = "\n".join(L)
    print(text)
    (HERE / "seg_models_results.md").write_text(text + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
