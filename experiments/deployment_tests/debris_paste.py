"""Tier 2 #8: pasted debris. Which detectors notice an unknown object lying on the rails?

Objects (RGBA, data/tier2/debris/objects): the real cardboard box from the storm (10th DSCF0348, cut out with SAM 2.1),
and rendered: a traffic cone (0.7 m), a tyre lying flat (0.65 m), a dark rubbish bag (0.6 m). Real sizes are turned
into pixels with each camera's perspective: car-box height vs image row from the E8 detections (car = 1.5 m tall).
Placement: on the rail zone (data/zones_v2) centre line at three depths (near / middle / far), in a 16-s stretch the
Track 2 truth calls clear (14 s); the object is present for the middle 8 s. On infrared night frames the object is grey. Brightness follows the local road brightness
(so it is dark at night), with a soft shadow. 8 recordings: both crossings, day and night, 2 each.

Detectors, one frame per second (detection = flagged for >= 3 consecutive seconds of the 8; control = the same
stretch without the object, same rule):
  yolo_vehicle   YOLO11n 960 (E8 classes): a box whose bottom quarter is >= 5% in the area (Track 2 rule)
  yolo_any       YOLO11n, any of the 80 COCO classes, box covering >= 30% of the object
  yolo_seg       YOLO11s-seg masks: >= 50 px on the object (the Track 2 truth model)
  segformer      SegFormer-B4 ADE20k, Track 2 classes (incl. box, bag, barrel): >= 50 px on the object
  m2f_notground  Mask2Former COCO panoptic, everything that is not ground: >= 50 px on the object
  vjepa / resnet distance of the patches under the object to the clear normal (truth-clear seconds of other recordings
                 of the same camera), held 3 s; threshold = 99th percentile of the same patches on clear seconds

    .venv-vjepa/bin/python experiments/deployment_tests/debris_paste.py
Writes experiments/deployment_tests/debris_results.md, data/tier2/debris/ (objects, examples, per-run results)
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.argv_saved = list(sys.argv); sys.argv = [sys.argv[0]]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "occupancy"))
sys.path.insert(0, str(ROOT / "experiments" / "anomaly"))
import eval_occupancy as E  # noqa: E402

A = E.A
OUT = ROOT / "data" / "tier2" / "debris"          # data folder kept its old name when the scripts moved
FEATS = ROOT / "data" / "vjepa_normal" / "feats"
RECS = ["10th_DSCF0311", "10th_DSCF0375", "10th_DSCF0270", "10th_DSCF0302",
        "bicentennial_DSCF0022", "bicentennial_DSCF0384", "bicentennial_DSCF0064", "bicentennial_DSCF0069"]
SIZES_M = {"cardboard box": 0.6, "cone": 0.7, "tyre": 0.65, "rubbish bag": 0.6}     # largest dimension
DEPTHS = {"near": 0.78, "middle": 0.55, "far": 0.32}                                # fraction down the rail zone
VEH = {"person", "bicycle", "car", "motorcycle", "bus", "truck"}
RNG = np.random.default_rng(5)


def video(rec):
    site, name = rec.split("_", 1)
    return cv2.VideoCapture(str(ROOT / "data" / "railwayvids" / site / "unclipped" / f"{name}.MP4"))


def read(cap, t):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * (cap.get(cv2.CAP_PROP_FPS) or 30))))
    ok, f = cap.read()
    return f if ok else None


# ------------------------------------------------------------------ objects
def make_objects():
    (OUT / "objects").mkdir(parents=True, exist_ok=True)
    objs = {}
    p = OUT / "objects" / "cardboard box.png"
    if not p.exists():
        from ultralytics import SAM
        f = read(video("10th_DSCF0348"), 15.5)
        box = [585, 318, 665, 426]
        r = SAM(str(ROOT / "weights" / "sam2.1_b.pt"))(f, bboxes=[box], verbose=False)[0]
        mk = (r.masks.data[0].cpu().numpy() > 0.5).astype(np.uint8)
        mk = cv2.resize(mk, (f.shape[1], f.shape[0]), interpolation=cv2.INTER_NEAREST)
        ys, xs = np.nonzero(mk)
        crop = f[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        alpha = (mk[ys.min():ys.max() + 1, xs.min():xs.max() + 1] * 255).astype(np.uint8)
        cv2.imwrite(str(p), np.dstack([crop, alpha]))
    S = 256
    if not (OUT / "objects" / "cone.png").exists():                     # rendered cone: orange, white band, dark base
        img = np.zeros((S, S, 4), np.uint8)
        top, base = (S // 2, 10), S - 30
        pts = np.array([[S // 2 - 8, top[1]], [S // 2 + 8, top[1]], [S // 2 + 52, base], [S // 2 - 52, base]], np.int32)
        cv2.fillPoly(img, [pts], (20, 100, 245, 255))
        cv2.fillPoly(img, [np.array([[S // 2 - 30, 120], [S // 2 + 30, 120], [S // 2 + 37, 145], [S // 2 - 37, 145]], np.int32)], (235, 235, 235, 255))
        cv2.rectangle(img, (S // 2 - 75, base), (S // 2 + 75, base + 18), (25, 25, 25, 255), -1)
        shade = np.linspace(0.75, 1.1, S)[None, :, None]
        img[..., :3] = np.clip(img[..., :3] * shade, 0, 255)
        cv2.imwrite(str(OUT / "objects" / "cone.png"), img)
    if not (OUT / "objects" / "tyre.png").exists():                     # tyre lying flat: dark annulus, seen from above at an angle
        img = np.zeros((S // 2, S, 4), np.uint8)
        cv2.ellipse(img, (S // 2, S // 4), (120, 55), 0, 0, 360, (28, 28, 28, 255), -1)
        cv2.ellipse(img, (S // 2, S // 4), (62, 26), 0, 0, 360, (0, 0, 0, 0), -1)
        noise = RNG.normal(0, 8, img.shape[:2])[..., None]
        img[..., :3] = np.clip(img[..., :3] + noise, 0, 255) * (img[..., 3:] > 0)
        cv2.ellipse(img, (S // 2, S // 4 - 6), (110, 48), 0, 200, 340, (70, 70, 70, 255), 3)
        cv2.imwrite(str(OUT / "objects" / "tyre.png"), img)
    if not (OUT / "objects" / "rubbish bag.png").exists():              # dark plastic bag: irregular blob, a few highlights
        img = np.zeros((S, S, 4), np.uint8)
        pts = np.array([[60, 230], [40, 160], [70, 90], [115, 60], [128, 25], [140, 60], [190, 95], [215, 165], [195, 232]], np.int32)
        cv2.fillPoly(img, [pts], (22, 22, 24, 255))
        for a, b in (((95, 120), (120, 200)), ((150, 110), (170, 190))):
            cv2.line(img, a, b, (75, 75, 80, 255), 4)
        img = cv2.GaussianBlur(img, (5, 5), 0)
        cv2.imwrite(str(OUT / "objects" / "rubbish bag.png"), img)
    for name in SIZES_M:
        objs[name] = cv2.imread(str(OUT / "objects" / f"{name}.png"), cv2.IMREAD_UNCHANGED)
    return objs


# ------------------------------------------------------------------ geometry
def px_per_m(rec):
    """Car-box height (px) as a linear function of the box bottom row; car = 1.5 m tall."""
    fr = json.loads((A.WORK / "yolo_full" / f"{rec}.json").read_text())["frames"]
    xs, ys = [], []
    for f in fr:
        for x1, y1, x2, y2, cls, conf in f["boxes"]:
            if cls == "car" and conf >= 0.6 and y2 < 715 and x1 > 5 and x2 < 1275:
                xs.append(y2); ys.append(y2 - y1)
    a, b = np.polyfit(xs, ys, 1)
    return lambda y: max(4.0, (a * y + b) / 1.5)


def placements(rec):
    z = json.loads((ROOT / "data" / "zones_v2" / f"{rec}.json").read_text())
    rail = np.zeros((720, 1280), np.uint8)
    cv2.fillPoly(rail, [np.round(np.float32(z["rail"])).astype(np.int32)], 1)
    rows = np.where(rail.any(1))[0]; y0, y1 = rows.min(), rows.max()
    out = {}
    for name, f in DEPTHS.items():
        y = int(y0 + f * (y1 - y0)); xs = np.where(rail[y])[0]
        out[name] = (int((xs.min() + xs.max()) / 2), y)
    return out


def clear_stretch(rec, truth, length=14):
    t = np.array(truth[rec]["t"], float); occ = truth[rec]["occ"]
    run, best = 0, None
    for i, v in enumerate(occ):
        run = run + 1 if v == 0 else 0
        if run >= length and t[i] >= 10:
            best = float(t[i - length + 1]); break
    return best


# ------------------------------------------------------------------ rendering
def paste(frame, obj, anchor, size_px):
    h, w = obj.shape[:2]; s = size_px / max(h, w)
    o = cv2.resize(obj, (max(2, int(w * s)), max(2, int(h * s))), interpolation=cv2.INTER_AREA)
    oh, ow = o.shape[:2]; cx, by = anchor
    x0, y0 = int(cx - ow / 2), int(by - oh)
    x0c, y0c, x1c, y1c = max(0, x0), max(0, y0), min(1280, x0 + ow), min(720, y0 + oh)
    if x1c <= x0c or y1c <= y0c:
        return frame, np.zeros(frame.shape[:2], bool)
    out = frame.copy()
    region = out[y0c:y1c, x0c:x1c].astype(np.float32)
    oc = o[y0c - y0:y1c - y0, x0c - x0:x1c - x0].astype(np.float32)
    alpha = oc[..., 3:] / 255.0
    bg = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)[max(0, by - oh):min(720, by + 10), max(0, x0 - ow):min(1280, x0 + 2 * ow)]
    gain = (float(bg.mean()) / 128.0) ** 0.8 if bg.size else 1.0
    sh = np.zeros(out.shape[:2], np.float32)                                   # soft shadow under the object
    cv2.ellipse(sh, (int(cx), int(by)), (max(2, int(ow * 0.55)), max(1, int(oh * 0.12))), 0, 0, 360, 1.0, -1)
    sh = cv2.GaussianBlur(sh, (0, 0), max(1.0, ow * 0.08))[..., None]
    out = (out.astype(np.float32) * (1 - 0.35 * sh)).astype(np.float32)
    region = out[y0c:y1c, x0c:x1c]
    rgb = np.clip(oc[..., :3] * gain, 0, 255)
    if cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[..., 1].mean() < 12:            # infrared night frame: grey object
        rgb = np.repeat(cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_BGR2GRAY)[..., None], 3, axis=2).astype(np.float32)
    out[y0c:y1c, x0c:x1c] = region * (1 - alpha) + rgb * alpha
    out = np.clip(out, 0, 255).astype(np.uint8)
    blur = cv2.GaussianBlur(out, (3, 3), 0.7)
    mask = np.zeros(out.shape[:2], bool); mask[y0c:y1c, x0c:x1c] = alpha[..., 0] > 0.5
    out[mask] = blur[mask]
    return out, mask


# ------------------------------------------------------------------ detectors
class Detectors:
    def __init__(self):
        from ultralytics import YOLO
        import seg_models as S
        self.S = S
        self.yolo = YOLO(str(ROOT / "weights" / "yolo11n.pt"))
        self.seg = YOLO(str(ROOT / "weights" / "yolo11s-seg.pt"))
        self.segf = S.SegFormer("nvidia/segformer-b4-finetuned-ade-512-512", S.ADE)
        self.m2f = S.M2F("not-ground")

    def frame_flags(self, frame, obj_mask, area):
        """Booleans per detector for one 1280x720 frame (object mask at 1280x720)."""
        out = {}
        r = self.yolo.predict(frame, imgsz=960, conf=0.25, verbose=False, device="mps")[0]
        veh = anyc = False
        for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy()):
            x1, y1, x2, y2 = b; name = self.yolo.names[int(c)]
            if name in VEH:
                fy1 = y2 - 0.25 * (y2 - y1)
                sl = area[int(max(0, fy1)):int(min(720, max(fy1 + 1, y2))), int(max(0, x1)):int(min(1280, max(x1 + 1, x2)))]
                veh |= bool(sl.size and sl.mean() >= 0.05)
            cov = obj_mask[int(max(0, y1)):int(min(720, y2)), int(max(0, x1)):int(min(1280, x2))].sum() / max(1, obj_mask.sum())
            anyc |= cov >= 0.3
        out["yolo_vehicle"], out["yolo_any"] = veh, anyc
        small = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA)
        om = cv2.resize(obj_mask.astype(np.uint8), (960, 540), interpolation=cv2.INTER_NEAREST) > 0
        rs = self.seg.predict(small, imgsz=960, conf=0.25, verbose=False, device="mps")[0]
        px = 0
        if rs.masks is not None:
            for mk in rs.masks.data.cpu().numpy():
                px += int(((cv2.resize(mk, (960, 540)) > 0.5) & om).sum())
        out["yolo_seg"] = px >= 50
        out["segformer"] = self.segf(small, om) >= 50
        out["m2f_notground"] = (self.m2f(small, om) >= 50) if self.m2f is not None else False
        return out


def clear_reference(rec, setup_of, truth):
    """Per patch (row, col): median unit feature over truth-clear seconds of other recordings of the setup, both models."""
    refs, clear_d = {}, {}
    others = [o for o in setup_of if setup_of[o] == setup_of[rec] and o != rec]
    for m in ("vjepa", "resnet"):
        pool = {}
        for o in others:
            d = np.load(FEATS / f"{o}.npz"); t = d["t"]
            tt = np.array(truth[o]["t"], float); occ = truth[o]["occ"]
            ok = np.array([occ[int(np.argmin(np.abs(tt - x)))] == 0 for x in t])
            idx = np.where(ok)[0]; idx = RNG.choice(idx, min(120, len(idx)), replace=False)
            f = d[m][idx].astype(np.float32); f /= np.linalg.norm(f, axis=-1, keepdims=True) + 1e-6
            for j, p in enumerate(zip(d["rows"].tolist(), d["cols"].tolist())):
                pool.setdefault(p, []).append(f[:, j])
        refs[m] = {}
        for p, v in pool.items():
            v = np.concatenate(v); med = np.median(v, axis=0); med /= np.linalg.norm(med) + 1e-6
            refs[m][p] = med
            clear_d[(m, p)] = float(np.quantile(1 - v @ med, 0.99))               # 99th percentile on clear seconds
    return refs, clear_d


def main() -> int:
    tic = time.perf_counter()
    objs = make_objects()
    truth = json.loads((ROOT / "data" / "occupancy_gt" / "truth_v1.json").read_text())
    setup_of = {r: json.loads((A.WORK / "zones" / f"{r}.json").read_text())["setup"] for r in truth}
    light = {r["recording"]: r["lighting"] for r in csv.DictReader(open(ROOT / "data" / "railway_crossing_stops_v4" / "annotations" / "recordings.csv"))}
    from pipelines.common.vjepa import FRAMES, STEP, VJepa
    sys.path.insert(0, str(ROOT / "experiments" / "anomaly"))
    import deep as Dp
    import torch
    vj, rn = VJepa(), Dp.ResNet()
    det = Detectors()
    rows_out = []
    (OUT / "examples").mkdir(parents=True, exist_ok=True)
    for rec in RECS:
        start = clear_stretch(rec, truth)
        if start is None:
            print(f"{rec}: no clear stretch", flush=True); continue
        p0, p1 = start + 3, start + 11                                          # object present (8 s)
        cap = video(rec); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        area = E.area_mask(rec) > 0
        scale = px_per_m(rec); places = placements(rec)
        refs, thr = clear_reference(rec, setup_of, truth)
        secs = np.arange(start, start + 14)
        for name, obj in [("none", None)] + list(objs.items()):
            for depth, (cx, by) in (places.items() if obj is not None else [("-", places["middle"])]):
                size = SIZES_M.get(name, 0.6) * scale(by)
                mask_ref = None
                flags = {k: [] for k in ("yolo_vehicle", "yolo_any", "yolo_seg", "segformer", "m2f_notground", "vjepa", "resnet")}
                for s in secs:
                    present = obj is not None and p0 <= s < p1
                    f = read(cap, float(s))
                    if obj is not None:
                        fp, mk = paste(f, obj, (cx, by), size)
                        mask_ref = mk if mask_ref is None else mask_ref
                        if present:
                            f = fp
                    om = mask_ref if mask_ref is not None else paste(f, objs["cardboard box"], (cx, by), SIZES_M["cardboard box"] * scale(by))[1]
                    fl = det.frame_flags(f, om, area)
                    for k, v in fl.items():
                        flags[k].append(v)
                    # V-JEPA / ResNet window around s
                    win = []
                    rb = []
                    for i in range(FRAMES):
                        tt = s + (i * STEP - FRAMES * STEP / 2) / fps
                        g = read(cap, tt)
                        if obj is not None and p0 <= tt < p1:
                            g = paste(g, obj, (cx, by), size)[0]
                        win.append(vj.prep(g))
                        if i % 2 == 0:
                            rb.append(cv2.cvtColor(cv2.resize(g, Dp.ResNet.size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
                    tok = vj.encode([win])[0]
                    x = torch.from_numpy(np.stack(rb)).permute(0, 3, 1, 2).float().div(255)
                    rf = rn(((x - Dp.MEAN) / Dp.STD).to(Dp.DEV)).permute(0, 2, 3, 1).numpy().mean(0)
                    rf /= np.linalg.norm(rf, axis=-1, keepdims=True) + 1e-6
                    ys, xs = np.nonzero(om)
                    pats = {(int(y // 45), int(x_ // 80)) for y, x_ in zip(ys[::7], xs[::7])}
                    for m, feat in (("vjepa", tok), ("resnet", rf)):
                        v = [(1 - feat[p] @ refs[m][p]) - thr[(m, p)] for p in pats if p in refs[m]]
                        flags[m].append(bool(v) and max(v) > 0)
                    if obj is not None and present and s == p0 + 5:
                        cv2.imwrite(str(OUT / "examples" / f"{rec}_{name}_{depth}.jpg"), f)
                sel = (secs >= p0) & (secs < p1) if obj is not None else (secs >= p0) & (secs < p1)
                for k, v in flags.items():
                    v = np.array(v)[sel]
                    hit = any(v[i:i + 3].all() for i in range(len(v) - 2))
                    rows_out.append({"recording": rec, "lighting": light[rec], "object": name, "depth": depth,
                                     "size_px": round(size, 1), "detector": k, "flagged_3s": bool(hit), "share": float(v.mean())})
            print(f"{rec} {name}: done ({time.perf_counter() - tic:.0f} s)", flush=True)
        json.dump(rows_out, open(OUT / "results.json", "w"), indent=1)
    report(rows_out)
    return 0


def report(rows):
    import collections
    dets = ["yolo_vehicle", "yolo_any", "yolo_seg", "segformer", "m2f_notground", "vjepa", "resnet"]
    names = {"yolo_vehicle": "YOLO, vehicle classes (Track 2 rule)", "yolo_any": "YOLO, any COCO class", "yolo_seg": "YOLO11s-seg",
             "segformer": "SegFormer ADE20k", "m2f_notground": "Mask2Former not-ground", "vjepa": "V-JEPA 2 vs clear normal",
             "resnet": "ResNet-18 vs clear normal"}
    def rate(f):
        v = [r["flagged_3s"] for r in rows if f(r)]
        return f"{np.mean(v):.0%} ({sum(v)}/{len(v)})" if v else "—"
    L = ["# Tier 2 #8: pasted debris on the rails", "",
         "Detected = flagged for >= 3 consecutive seconds of the 8 s the object is there. False = the same on the same stretch "
         "without an object.", "",
         "| Detector | All objects | cardboard box | cone | tyre | rubbish bag | day | night | near | middle | far | False (no object) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for d in dets:
        cells = [rate(lambda r: r["detector"] == d and r["object"] != "none")]
        cells += [rate(lambda r, o=o: r["detector"] == d and r["object"] == o) for o in SIZES_M]
        cells += [rate(lambda r, l=l: r["detector"] == d and r["object"] != "none" and r["lighting"] == l) for l in ("day", "night")]
        cells += [rate(lambda r, p=p: r["detector"] == d and r["object"] != "none" and r["depth"] == p) for p in DEPTHS]
        cells.append(rate(lambda r: r["detector"] == d and r["object"] == "none"))
        L.append(f"| {names[d]} | " + " | ".join(cells) + " |")
    sz = collections.defaultdict(list)
    for r in rows:
        if r["object"] != "none" and r["detector"] == "yolo_seg":
            sz[r["depth"]].append(r["size_px"])
    L += ["", "Object size in pixels (largest side): " + ", ".join(f"{k} {np.median(v):.0f}" for k, v in sz.items()) + ".",
          "Examples: `data/tier2/debris/examples/`."]
    text = "\n".join(L)
    print(text)
    (HERE / "debris_results.md").write_text(text + "\n")


if __name__ == "__main__":
    if "--report" in sys.argv_saved:
        report(json.load(open(OUT / "results.json")))
    else:
        raise SystemExit(main())
