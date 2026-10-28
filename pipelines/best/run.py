"""The best pipeline so far (Oct 2026): both tracks, with confidence levels and a review queue.

  Track 1  YOLO11m (960 px, 5 fps) + E8 stop rule (box keeps overlapping its first position >= 3 s) on the hand-drawn
           zones (E39): ON THE TRACKS if >= 5 % of the footprint (bottom quarter of the box) is in the rail zone, TOO
           CLOSE if >= 10 % is in a too-close area (5 % for the too-close areas beyond the tracks, E42 'D'). Plus the
           E42 dwell rule 'C': a vehicle on the rails >= 5 s, moving or not, is ON THE TRACKS (rule = dwell). Level HIGH
           if the V-JEPA kNN also says danger during the alarm (>= 0.5), else NORMAL. E41 = --dwell-s 0 --far-share 0.10.
  CHECK    V-JEPA 2 kNN (k = 50, memory of labelled seconds from the same camera) says danger >= 0.6 for 3 s and no
           Track 1 alarm within 1 s -> an item for the operator, optionally with a VLM description (Qwen3-VL-8B) and a
           measured fact from optical flow (RAFT: how long a vehicle in the area stood still).
  Track 2  some box (any class) with >= 5 % of its bottom quarter in the area (rail zone + too-close areas), occupied
           >= 3 s with gaps <= 2 s.

Steps (all from the repository root):
  python -m pipelines.best.run analyse  --video V.MP4 --zones Z.json --out-dir D [--device cuda]
        -> D/detections.json, track1.json, track2.json, features.npz (V-JEPA, one row per second), empty.jpg
  python -m pipelines.best.run track1   --zones Z.json --out-dir D [--dwell-s 5] [--far-share 0.05]
        re-runs only the Track 1 rules on D/detections.json (analyse does this too)
  python -m pipelines.best.run memory   --runs D1 D2 ... --labels L1.json L2.json ... --out memory.npz
        labels: {"t": [...], "label": ["danger" | "safe" | null, ...]} per second of each run
  python -m pipelines.best.run score    --out-dir D --memory memory.npz
        -> D/alarms.json (Track 1 with level), D/check_queue.json, D/summary.json
  python -m pipelines.best.run describe --video V.MP4 --zones Z.json --out-dir D [--flow] [--vlm Qwen/Qwen3-VL-8B-Instruct]
        -> adds a description, a category (A-F, see experiments/vlm/queue_review.py) and the flow fact to each CHECK item
Zones: {"rail": [[x, y], ...], "approach": [[[x, y], ...], ...]} in the video's own pixels (data/zones_v2 format).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from pipelines.common.geometry import DrawnZones, StationaryClusters, alert_intervals, drawn_stop_events, dwell_events, merge_intervals, overlaps
from pipelines.common.yolo import detect_video

K_NN, P_HIGH, P_CHECK, HOLD = 50, 0.5, 0.6, 3


# ------------------------------------------------------------------ analyse
def area_patches(zones: DrawnZones, grid: int = 16):
    a = cv2.resize((zones.area > 0).astype(np.float32), (grid, grid), interpolation=cv2.INTER_AREA)
    return np.where(a >= 0.10)


def vjepa_features(video: str, zones: DrawnZones, device: str | None, max_seconds: float | None = None):
    """one window per second (16 frames, every 4th), pooled over the area patches: mean and max of the unit tokens"""
    from pipelines.common.vjepa import FRAMES, STEP, VJepa
    vj = VJepa(device=device)
    rows, cols = area_patches(zones)
    cap = cv2.VideoCapture(str(video)); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0; hop = max(1, int(round(fps)))
    buf: deque = deque(maxlen=FRAMES); pend, ts, feats = [], [], []

    def flush():
        tok = vj.encode([w for w, _ in pend])[:, rows, cols]          # (B, P, D) unit-norm
        feats.append(np.concatenate([tok.mean(1), tok.max(1)], axis=1).astype(np.float32)); ts.extend(t for _, t in pend); pend.clear()
    i = 0
    while cap.grab():
        if max_seconds is not None and i / fps > max_seconds:
            break
        if i % STEP == 0:
            ok, f = cap.retrieve()
            if ok:
                buf.append(vj.prep(f))
        if len(buf) == FRAMES and i % hop == 0:
            pend.append((list(buf), (i - FRAMES * STEP / 2) / fps))
            if len(pend) == 8:
                flush()
        i += 1
    if pend:
        flush()
    return np.array(ts, np.float32), np.concatenate(feats)


def empty_reference(video: str, det: dict, zones: DrawnZones, n: int = 30):
    """median of frames where nothing is in the area (the 'empty crossing' picture for the operator / VLM)"""
    free = [f["t"] for f in det["frames"] if not zones.occupied(f["boxes"])]
    if not free:
        return None
    cap = cv2.VideoCapture(str(video)); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0; imgs = []
    for t in np.array(free)[np.linspace(0, len(free) - 1, min(n, len(free))).astype(int)]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps))); ok, f = cap.read()
        if ok:
            imgs.append(f)
    return np.median(np.stack(imgs), axis=0).astype(np.uint8) if imgs else None


def device_info(device):
    """the device the models will run on; stops if a GPU was asked for and none is visible"""
    import torch
    if device and device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise SystemExit("--device cuda but torch sees no GPU")
        return {"device": device, "gpu": torch.cuda.get_device_name(0)}
    return {"device": device or "auto", "gpu": None}


def track1_events(det: dict, zone_file, dwell_s: float = 5.0, far_share: float = 0.05) -> list[dict]:
    zones = DrawnZones.load(zone_file, tuple(det["size"]), far_share=far_share or None)
    cl = StationaryClusters()
    for fr in det["frames"]:
        cl.update(fr["t"], fr["boxes"])
    ev = drawn_stop_events(cl.finish(), zones)
    if dwell_s > 0:                                         # dwell alarms not already covered by an ON stop alarm (+-1 s)
        spans = merge_intervals([(e["alarm_at"] - 1.0, e["end"] + 1.0) for e in ev if e["kind"] == "on"], gap=0.0)
        ev += [d for d in dwell_events(det["frames"], zones, dwell_s)
               if not any(a <= d["alarm_at"] and d["end"] <= b for a, b in spans)]
    return sorted(ev, key=lambda e: e["start"])


def track1(a) -> int:
    out = Path(a.out_dir); det = json.loads((out / "detections.json").read_text())
    stops = track1_events(det, a.zones, a.dwell_s, a.far_share)
    (out / "track1.json").write_text(json.dumps(stops, indent=1))
    print(out, f"{len(stops)} Track 1 events ({sum(e.get('rule') == 'dwell' for e in stops)} dwell)", flush=True)
    return 0


def analyse(a) -> int:
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True); tic = time.perf_counter(); times = device_info(a.device)
    det_p = out / "detections.json"
    if det_p.exists():
        det = json.loads(det_p.read_text())
    else:
        det = detect_video(a.video, weights=a.weights, imgsz=a.imgsz, device=a.device, max_seconds=a.max_seconds)
        det_p.write_text(json.dumps(det))
    times["detect_s"] = round(time.perf_counter() - tic, 1)
    zones = DrawnZones.load(a.zones, tuple(det["size"]))
    stops = track1_events(det, a.zones, a.dwell_s, a.far_share)
    (out / "track1.json").write_text(json.dumps(stops, indent=1))
    ft = [f["t"] for f in det["frames"]]; occ = [zones.occupied(f["boxes"]) for f in det["frames"]]
    (out / "track2.json").write_text(json.dumps({"t": ft, "occupied": occ, "alerts": alert_intervals(ft, occ)}))
    if not (out / "features.npz").exists():
        t1 = time.perf_counter(); t, f = vjepa_features(a.video, zones, a.device, a.max_seconds)
        np.savez_compressed(out / "features.npz", t=t, x=f.astype(np.float16)); times["vjepa_s"] = round(time.perf_counter() - t1, 1)
    ref = empty_reference(a.video, det, zones)
    if ref is not None:
        cv2.imwrite(str(out / "empty.jpg"), ref, [cv2.IMWRITE_JPEG_QUALITY, 92])
    import torch
    if torch.cuda.is_available():
        times["gpu_peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)    # > 0 only if the models ran on the GPU
    (out / "timing.json").write_text(json.dumps(times))
    print(out, f"{len(stops)} stops, {len(json.loads((out / 'track2.json').read_text())['alerts'])} Track 2 alerts", times, flush=True)
    return 0


# ------------------------------------------------------------------ memory + score
def knn_model():
    from sklearn.decomposition import PCA
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import Normalizer, StandardScaler
    return make_pipeline(StandardScaler(), PCA(128, random_state=0), Normalizer(), KNeighborsClassifier(K_NN, weights="distance"))


def memory(a) -> int:
    X, y = [], []
    for run, lab in zip(a.runs, a.labels):
        f = np.load(Path(run) / "features.npz"); L = json.loads(Path(lab).read_text())
        lt = np.array(L["t"], float)
        for t, x in zip(f["t"], f["x"]):
            i = int(np.argmin(np.abs(lt - t)))
            if abs(lt[i] - t) <= 0.6 and L["label"][i] in ("danger", "safe"):
                X.append(x); y.append(L["label"][i] == "danger")
    np.savez_compressed(a.out, x=np.array(X, np.float16), y=np.array(y, bool))
    print(a.out, len(y), "labelled seconds,", int(np.sum(y)), "danger")
    return 0


def persist(p, k=HOLD):
    run = np.array([p[i:i + k].min() for i in range(len(p) - k + 1)])
    return np.r_[run, np.full(k - 1, run[-1] if len(run) else 0)]


def stretches(t, flag):
    out, s0 = [], None
    for i, x in enumerate(flag):
        if x and s0 is None:
            s0 = i
        if not x and s0 is not None:
            out.append((float(t[s0]) - 1, float(t[min(i + 1, len(t) - 1)]) + 1)); s0 = None
    if s0 is not None:
        out.append((float(t[s0]) - 1, float(t[-1]) + 1))
    return merge_intervals(out)


def score(a) -> int:
    out = Path(a.out_dir); m = np.load(a.memory); f = np.load(out / "features.npz")
    model = knn_model().fit(m["x"].astype(np.float32), m["y"].astype(int))
    p = model.predict_proba(f["x"].astype(np.float32))[:, 1]; t = f["t"]; pp = persist(p)
    stops = json.loads((out / "track1.json").read_text())
    alarms = []
    for s in stops:
        sel = (t >= s["alarm_at"] - 1) & (t <= s["end"] + 1)
        conf = float(pp[sel].max()) if sel.any() else 0.0
        alarms.append(dict(s, level="HIGH" if conf >= P_HIGH else "NORMAL", vjepa_danger=round(conf, 3)))
    spans = [(s["alarm_at"], s["end"]) for s in stops]
    queue = [{"start": round(x, 1), "end": round(y, 1), "vjepa_danger": round(float(pp[(t >= x) & (t <= y)].max()), 3)}
             for x, y in stretches(t, pp >= P_CHECK) if not any(overlaps(x, y, s0, s1, 1.0) for s0, s1 in spans)]
    qp = out / "check_queue.json"                           # re-scoring keeps the descriptions of unchanged CHECK items
    old = {(q["start"], q["end"]): q for q in (json.loads(qp.read_text()) if qp.exists() else [])}
    queue = [dict(old.get((q["start"], q["end"]), {}), **q) for q in queue]
    (out / "alarms.json").write_text(json.dumps(alarms, indent=1)); qp.write_text(json.dumps(queue, indent=1))
    np.savez_compressed(out / "danger.npz", t=t, p=p.astype(np.float32))
    t2 = json.loads((out / "track2.json").read_text())["alerts"]
    summ = {"track1_alarms": len(alarms), "high": sum(x["level"] == "HIGH" for x in alarms), "check_items": len(queue),
            "track2_alerts": len(t2), "memory_seconds": int(len(m["y"]))}
    (out / "summary.json").write_text(json.dumps(summ, indent=1)); print(out, summ, flush=True)
    return 0


# ------------------------------------------------------------------ describe (VLM + optical flow)
PROMPT = """You are helping an operator who monitors a railway grade crossing with a fixed traffic camera.
Image 1 shows the crossing when it is empty (normal view). Images 2, 3 and 4 are the current scene at {times}.
In every image the railway tracks are outlined in RED. The areas right next to the tracks, where a vehicle is too close to
the tracks, are outlined in ORANGE.{fact}

First describe in one or two sentences what is in or next to the red and orange areas in images 2-4, and whether it moves
between the images. Then choose the ONE category that fits best:
A. A vehicle is stopped on the tracks (inside the red area) and stays there in images 2-4.
B. A vehicle is stopped right next to the tracks (inside an orange area, or touching the red area) and stays there.
C. Vehicles only drive through or past; nothing stays in or next to the red area.
D. A vehicle is waiting, but clearly back from the tracks (outside the red and orange areas).
E. Something that is not a vehicle is on or next to the tracks (for example a box, debris, a cone, a tyre, a bag, a branch, a person, an animal).
F. Nothing is there that was not in image 1; only light, glare, headlights, rain, shadows or reflections differ.

Answer in exactly this format:
DESCRIPTION: <your description>
CATEGORY: <one letter>"""


def draw(img, zones: DrawnZones):
    out = img.copy()
    for m, col in ((zones.close, (0, 165, 255)), (zones.rail, (0, 0, 255))):
        cnt, _ = cv2.findContours((m > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnt, -1, col, 2, cv2.LINE_AA)
    return cv2.resize(out, (960, 540), interpolation=cv2.INTER_AREA)


def still_fact(video, det, zones, a, b, raft, device):
    """RAFT flow over the item's 5-fps frames: the longest time some box in the area stayed still (< 0.1 box-heights/s)"""
    import torch
    fr = [f for f in det["frames"] if a - 0.2 <= f["t"] <= b]
    if len(fr) < 3:
        return None
    cap = cv2.VideoCapture(str(video)); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0; imgs = []
    for f in fr:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(f["t"] * fps))); ok, im = cap.read()
        imgs.append(cv2.resize(im, (640, 360), interpolation=cv2.INTER_AREA))
    tens = lambda im: torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().div(127.5).sub(1)
    fl = []
    with torch.no_grad():                      # batches of 16 frame pairs (a long item has hundreds of frames)
        for i in range(0, len(imgs) - 1, 16):
            j = min(len(imgs) - 1, i + 16)
            fl.append(raft(torch.stack([tens(x) for x in imgs[i:j]]).to(device), torch.stack([tens(x) for x in imgs[i + 1:j + 1]]).to(device),
                           num_flow_updates=12)[-1].permute(0, 2, 3, 1).cpu().numpy())
    fl = np.concatenate(fl)
    run = best = 0; nbox = 0
    for k in range(1, len(fr)):
        flow = fl[k - 1]; area_boxes = [bx for bx in fr[k]["boxes"] if zones.occupied([bx])]
        mask = np.ones(flow.shape[:2], bool)
        for bx in fr[k]["boxes"]:
            mask[int(bx[1] / 2):int(bx[3] / 2) + 1, int(bx[0] / 2):int(bx[2] / 2) + 1] = False
        g = np.median(flow[mask], axis=0) if mask.sum() > 500 else np.zeros(2)
        speeds = []
        for x1, y1, x2, y2, *_ in area_boxes:
            sub = flow[int(y1 / 2):int(y2 / 2) + 1, int(x1 / 2):int(x2 / 2) + 1].reshape(-1, 2) - g
            speeds.append(np.percentile(np.linalg.norm(sub, axis=1), 75) * 10 / max(1.0, y2 - y1))
        nbox += bool(area_boxes)
        run = run + 1 if speeds and min(speeds) < 0.1 else 0; best = max(best, run)
    return {"longest_still_s": round(best * 0.2, 1), "frames_with_vehicle_in_area": f"{nbox}/{len(fr) - 1}"}


def describe(a) -> int:
    """one job (--video/--zones/--out-dir) or many (--jobs file.json: [[video, zones, out_dir], ...]); models loaded once"""
    import torch
    jobs = json.loads(Path(a.jobs).read_text()) if a.jobs else [[a.video, a.zones, a.out_dir]]
    dev = a.device or "cuda"
    raft = None
    if a.flow:
        from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
        raft = raft_large(weights=Raft_Large_Weights.DEFAULT).to(dev).eval()
    print("describe on", device_info(dev), flush=True)
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(a.vlm); vlm = AutoModelForImageTextToText.from_pretrained(a.vlm, torch_dtype=torch.bfloat16, device_map=dev).eval()
    for video, zfile, out_dir in jobs:
        describe_one(video, zfile, Path(out_dir), proc, vlm, raft, dev)
    return 0


def describe_one(video, zfile, out, proc, vlm, raft, dev):
    import torch
    from PIL import Image
    det = json.loads((out / "detections.json").read_text()); zones = DrawnZones.load(zfile, tuple(det["size"]))
    q = json.loads((out / "check_queue.json").read_text())
    if not q:
        print(out, "no CHECK items, described", flush=True); return
    ref = cv2.imread(str(out / "empty.jpg")) if (out / "empty.jpg").exists() else np.zeros((det["size"][1], det["size"][0], 3), np.uint8)
    cap = cv2.VideoCapture(str(video)); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    for it in q:
        s, e = it["start"], it["end"]; ts = [s + (e - s) * k for k in (0.2, 0.5, 0.8)]
        pics = [draw(ref, zones)]
        for x in ts:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(x * fps))); ok, f = cap.read(); pics.append(draw(f, zones))
        fact = ""
        if raft is not None:
            it["flow"] = still_fact(video, det, zones, s, e, raft, dev)
            if it["flow"]:
                fact = ("\nMeasured by the system (optical flow): the longest time a vehicle in or next to the red and orange areas "
                        f"stood still during this item is {it['flow']['longest_still_s']} s.")
        text = PROMPT.format(times=", ".join(f"{x - ts[0]:.0f} s" for x in ts), fact=fact)
        msgs = [{"role": "user", "content": [{"type": "image", "image": Image.fromarray(cv2.cvtColor(p, cv2.COLOR_BGR2RGB))} for p in pics]
                 + [{"type": "text", "text": text}]}]
        inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(dev)
        with torch.no_grad():
            gen = vlm.generate(**inp, max_new_tokens=250, do_sample=False)
        raw = proc.batch_decode(gen[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
        mm = re.search(r"CATEGORY:\s*\**\s*([A-F])", raw)
        key = "vlm_flow" if raft is not None else "vlm"
        it[key] = {"category": mm.group(1) if mm else None, "keep": (mm.group(1) in "ABE") if mm else True,
                   "description": raw.split("DESCRIPTION:")[-1].split("CATEGORY")[0].strip()}
    (out / "check_queue.json").write_text(json.dumps(q, indent=1)); print(out, len(q), "CHECK items, described", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("analyse"); p.add_argument("--video", required=True); p.add_argument("--zones", required=True)
    p.add_argument("--out-dir", required=True); p.add_argument("--device"); p.add_argument("--weights", default="weights/yolo11m.pt")
    p.add_argument("--imgsz", type=int, default=960); p.add_argument("--max-seconds", type=float, help="smoke tests")
    for p in (p, sub.add_parser("track1")):
        p.add_argument("--dwell-s", type=float, default=5.0, help="dwell rule: on the rails this long, moving or not (0 = off, E41)")
        p.add_argument("--far-share", type=float, default=0.05, help="too-close share beyond the tracks (0.10 = as near side, E41)")
    p.add_argument("--zones", required=True); p.add_argument("--out-dir", required=True)
    p = sub.add_parser("memory"); p.add_argument("--runs", nargs="+", required=True); p.add_argument("--labels", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("score"); p.add_argument("--out-dir", required=True); p.add_argument("--memory", required=True)
    p = sub.add_parser("describe"); p.add_argument("--video"); p.add_argument("--zones"); p.add_argument("--out-dir")
    p.add_argument("--jobs", help="JSON list of [video, zones, out_dir]"); p.add_argument("--device"); p.add_argument("--flow", action="store_true")
    p.add_argument("--vlm", default="Qwen/Qwen3-VL-8B-Instruct")
    a = ap.parse_args()
    return {"analyse": analyse, "track1": track1, "memory": memory, "score": score, "describe": describe}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
