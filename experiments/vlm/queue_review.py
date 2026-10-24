"""E33: can a local VLM review the CHECK queue (V-JEPA danger with no YOLO + geometry alarm)?

Items
  queue    every CHECK item of the published logistic-regression queue (threshold 0.5) and of the kNN queue (k=50,
           threshold 0.6; check_queue_models.py), Track 1, v4 labels. Truth: "real" = overlaps an alarm-worthy clip
           (on the tracks / too close), "false" = overlaps only safe clips, "unlabelled" = no clip.
  debris   pasted objects (debris_paste.py: cardboard box, cone, tyre, rubbish bag) on the middle of the rail zone, 8
           recordings (day + night), plus the same 8 stretches without an object (controls).
View (one prompt, shown 4 images): 1 = the empty crossing (data/railwayvids_work/refs), 2-4 = three frames spread over
the item; rail zone outlined RED, too-close areas ORANGE (zones_v2, drawn by hand). The VLM describes, then picks one
category:
  A vehicle stopped ON the tracks          B vehicle stopped right next to the tracks     E non-vehicle object on/near
  C vehicles only passing                  D vehicle waiting, clearly back from the tracks F nothing / light, glare, rain
KEEP = A, B or E (stays in the queue for the operator); DROP = C, D, F.
Models: Qwen3-VL-8B and -4B (MLX 4-bit, local, greedy).
Collage views (E33b): the same pictures tiled into ONE image, each tile labelled in its corner ("EMPTY" or the time in
seconds from the first frame), read left to right, top to bottom:
  c3  2x2: the empty crossing + the same 3 frames as above (only the packaging changes)
  c8  3x3: the empty crossing + 8 frames evenly spread over the item (more moments)

    .venv-vjepa/bin/python experiments/vlm/queue_review.py --prepare        # items + images
    .venv-vjepa/bin/python experiments/vlm/queue_review.py --collage        # c3 and c8 collages
    .venv-vlm/bin/python   experiments/vlm/queue_review.py --run 8B         # and --run 4B; add --view c3 / c8
    .venv-vjepa/bin/python experiments/vlm/queue_review.py --score
Writes data/vlm_runs/queue_review/{items.json,frames/,<model>.jsonl} and experiments/vlm/queue_review_results.md
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] if len(HERE.parents) > 1 else HERE      # on the Colab VM the file sits in /content
ARGS = list(sys.argv[1:]); sys.argv = [sys.argv[0]]
RUN = ROOT / "data" / "vlm_runs" / "queue_review"
REFS = ROOT / "data" / "railwayvids_work" / "refs"
Z2 = ROOT / "data" / "zones_v2"
MODELS = {"8B": "mlx-community/Qwen3-VL-8B-Instruct-4bit", "4B": "mlx-community/Qwen3-VL-4B-Instruct-4bit"}
KEEP = {"A", "B", "E"}

PROMPT = """You are helping an operator who monitors a railway grade crossing with a fixed traffic camera.
Image 1 shows the crossing when it is empty (normal view). Images 2, 3 and 4 are the current scene at {times}.
In every image the railway tracks are outlined in RED. The areas right next to the tracks, where a vehicle is too close to
the tracks, are outlined in ORANGE.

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


COLLAGE_PROMPT = """You are helping an operator who monitors a railway grade crossing with a fixed traffic camera.
The image is a grid of {n} pictures from the same camera; read them left to right, top to bottom. The first picture,
labelled EMPTY, shows the crossing when it is empty (normal view). The other {m} pictures are the current scene in time
order; each is labelled with its time in seconds ({times}).
In every picture the railway tracks are outlined in RED. The areas right next to the tracks, where a vehicle is too close
to the tracks, are outlined in ORANGE.

First describe in one or two sentences what is in or next to the red and orange areas in the timed pictures, and whether
it moves from one picture to the next. Then choose the ONE category that fits best:
A. A vehicle is stopped on the tracks (inside the red area) and stays there in the timed pictures.
B. A vehicle is stopped right next to the tracks (inside an orange area, or touching the red area) and stays there.
C. Vehicles only drive through or past; nothing stays in or next to the red area.
D. A vehicle is waiting, but clearly back from the tracks (outside the red and orange areas).
E. Something that is not a vehicle is on or next to the tracks (for example a box, debris, a cone, a tyre, a bag, a branch, a person, an animal).
F. Nothing is there that was not in the EMPTY picture; only light, glare, headlights, rain, shadows or reflections differ.

Answer in exactly this format:
DESCRIPTION: <your description>
CATEGORY: <one letter>"""
VIEWS = {"c3": 3, "c8": 8}


# ------------------------------------------------------------------ drawing
def draw(img, rec):
    z = json.loads((Z2 / f"{rec}.json").read_text())
    out = img.copy()
    for q in z["approach"]:
        cv2.polylines(out, [np.round(np.float32(q)).astype(np.int32)], True, (0, 165, 255), 2, cv2.LINE_AA)
    cv2.polylines(out, [np.round(np.float32(z["rail"])).astype(np.int32)], True, (0, 0, 255), 2, cv2.LINE_AA)
    return cv2.resize(out, (960, 540), interpolation=cv2.INTER_AREA)


def prepare() -> int:
    sys.path.insert(0, str(ROOT / "experiments" / "deployment_tests"))
    sys.path.insert(0, str(ROOT / "experiments" / "vjepa_normal"))
    import classifiers as C
    import debris_paste as D
    Z, A = C.Z, C.A
    import csv
    segl = [{"recording": s["recording"], "cls": Z.cls_of(s["sublabel"]), "start": float(s["event_start_s"]),
             "end": float(s["event_end_s"]), "id": s["segment_id"], "sub": s["sublabel"]}
            for s in csv.DictReader(open(C.DS / "annotations" / "segments.csv"))]
    recs = sorted(p.stem for p in (ROOT / "data" / "vjepa_normal" / "scores").glob("*.npz"))
    e8 = C.e8_alarms(recs)
    items = []
    for r in recs:
        S = np.load(ROOT / "data" / "vjepa_normal" / "scores" / f"{r}.npz")
        K = np.load(ROOT / "data" / "vjepa_normal" / "scores_e32" / f"{r}.npz")
        t = S["t"]
        q = {"lr": C.stretches(t, Z.persist(S["clf_vjepa"][:, None]) >= 0.5),
             "knn": C.stretches(t, Z.persist(K["kNN_k50"][:, None]) >= 0.6)}
        q = {k: [ab for ab in v if not any(A.overlaps(ab[0], ab[1], a, b, 1.0) for a, b in e8[r])] for k, v in q.items()}
        for a, b in A.merge(q["lr"] + q["knn"]):
            hit = [s for s in segl if s["recording"] == r and A.overlaps(a, b, s["start"], s["end"])]
            cls = {s["cls"] for s in hit} - {None}
            truth = "real" if cls & {"on", "close"} else "false" if hit else "unlabelled"
            items.append({"id": f"q{len(items):03d}", "kind": "queue", "recording": r, "start": round(a, 1), "end": round(b, 1),
                          "in_lr": any(A.overlaps(a, b, x, y, 0) for x, y in q["lr"]),
                          "in_knn": any(A.overlaps(a, b, x, y, 0) for x, y in q["knn"]),
                          "truth": truth, "clips": [f"{s['id']}:{s['sub']}" for s in hit],
                          "seg_idx": [f"{s['recording']}|{s['start']}" for s in hit if s["cls"] in ("on", "close")
                                      and not any(A.overlaps(x, y, s["start"], s["end"]) for x, y in e8[r])]})  # missed by YOLO
    # pasted debris and controls
    truth2 = json.loads((ROOT / "data" / "occupancy_gt" / "truth_v1.json").read_text())
    objs = D.make_objects()
    for r in D.RECS:
        st = D.clear_stretch(r, truth2)
        if st is None:
            continue
        cx, by = D.placements(r)["middle"]; scale = D.px_per_m(r)
        for name in ["none"] + list(objs):
            items.append({"id": f"d{len(items):03d}", "kind": "debris", "recording": r, "start": st + 4, "end": st + 10,
                          "object": name, "anchor": [cx, by], "size_px": D.SIZES_M.get(name, 0.6) * scale(by),
                          "truth": "control" if name == "none" else "debris"})
    # images
    fdir = RUN / "frames"; fdir.mkdir(parents=True, exist_ok=True)
    for it in items:
        r = it["rec"] = it["recording"]
        cap = D.video(r)
        a, b = it["start"], it["end"]
        ts = [a + (b - a) * f for f in (0.2, 0.5, 0.8)]
        it["times"] = [round(x, 1) for x in ts]
        paths = [str(fdir / f"{it['id']}_0.jpg")]
        cv2.imwrite(paths[0], draw(cv2.imread(str(REFS / f"{r}.png")), r), [cv2.IMWRITE_JPEG_QUALITY, 90])
        for k, x in enumerate(ts):
            f = D.read(cap, x)
            if it.get("object") not in (None, "none"):
                f = D.paste(f, objs[it["object"]], tuple(it["anchor"]), it["size_px"])[0]
            p = str(fdir / f"{it['id']}_{k + 1}.jpg"); cv2.imwrite(p, draw(f, r), [cv2.IMWRITE_JPEG_QUALITY, 90]); paths.append(p)
        it["images"] = paths
        del it["rec"]
    (RUN / "items.json").write_text(json.dumps(items, indent=1))
    from collections import Counter
    print(len(items), Counter((i["kind"], i["truth"]) for i in items))
    return 0


def tile(img, label):
    t = cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)
    (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    cv2.rectangle(t, (0, 0), (w + 16, h + 16), (0, 0, 0), -1)
    cv2.putText(t, label, (8, h + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.rectangle(t, (0, 0), (639, 359), (255, 255, 255), 2)
    return t


def collage() -> int:
    """c3 / c8 collages for every item (frames of c3 = the separate images; c8 = 8 new frames over the item)"""
    sys.path.insert(0, str(ROOT / "experiments" / "deployment_tests"))
    import debris_paste as D
    items = json.loads((RUN / "items.json").read_text()); objs = D.make_objects()
    for view, n in VIEWS.items():
        d = RUN / f"collage_{view}"; d.mkdir(exist_ok=True)
        for it in items:
            r = it["recording"]
            if n == 3:
                ts = it["times"]; frames = [cv2.imread(p) for p in it["images"][1:]]
            else:
                a, b = it["start"], it["end"]; ts = [round(a + (b - a) * (k + 0.5) / n, 1) for k in range(n)]
                cap = D.video(r); frames = []
                for x in ts:
                    f = D.read(cap, x)
                    if it.get("object") not in (None, "none"):
                        f = D.paste(f, objs[it["object"]], tuple(it["anchor"]), it["size_px"])[0]
                    frames.append(draw(f, r))
            tiles = [tile(cv2.imread(it["images"][0]), "EMPTY")] + [tile(f, f"t = {x - ts[0]:.1f} s") for f, x in zip(frames, ts)]
            cols = 2 if len(tiles) == 4 else 3
            rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
            p = d / f"{it['id']}.jpg"; cv2.imwrite(str(p), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
            it[f"collage_{view}"] = str(p); it[f"collage_{view}_times"] = [round(x - ts[0], 1) for x in ts]
        print(view, "done", flush=True)
    (RUN / "items.json").write_text(json.dumps(items, indent=1))
    return 0


def run(size, view=None) -> int:
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    items = json.loads((RUN / "items.json").read_text())
    out = RUN / (f"{size}.jsonl" if view is None else f"{size}_{view}.jsonl")
    done = {json.loads(x)["id"] for x in out.read_text().splitlines()} if out.exists() else set()
    model, processor = load(MODELS[size])
    with open(out, "a") as fo:
        for it in items:
            if it["id"] in done:
                continue
            if view is None:
                rel = [x - it["times"][0] for x in it["times"]]
                text = PROMPT.format(times=", ".join(f"{x:.0f} s" for x in rel)); imgs = it["images"]
            else:
                tt = it[f"collage_{view}_times"]
                text = COLLAGE_PROMPT.format(n=len(tt) + 1, m=len(tt), times=", ".join(f"{x:.1f} s" for x in tt))
                imgs = [it[f"collage_{view}"]]
            formatted = apply_chat_template(processor, model.config, text, num_images=len(imgs))
            tic = time.perf_counter()
            gen = generate(model, processor, formatted, image=imgs, max_tokens=250, temperature=0.0, verbose=False)
            raw = (gen.text if hasattr(gen, "text") else str(gen)).strip()
            m = re.search(r"CATEGORY:\s*\**\s*([A-F])", raw)
            rec = {"id": it["id"], "category": m.group(1) if m else None, "seconds": round(time.perf_counter() - tic, 1), "text": raw}
            fo.write(json.dumps(rec) + "\n"); fo.flush()
            print(it["id"], it["truth"], rec["category"], rec["seconds"], "s", flush=True)
    return 0


def score() -> int:
    from collections import Counter
    items = {i["id"]: i for i in json.loads((RUN / "items.json").read_text())}
    hours = 3.77
    L = ["# E33: a local VLM reviewing the CHECK queue (Qwen3-VL, MLX 4-bit)", "",
         "Each item: the empty crossing + 3 frames over the item, rail zone red, too-close areas orange. The VLM describes "
         "the scene and picks a category; A (stopped on the tracks), B (stopped right next to them) and E (non-vehicle "
         "object) stay in the queue, C (passing), D (waiting back from the tracks) and F (nothing / light) are dropped.", ""]
    q = [i for i in items.values() if i["kind"] == "queue"]
    L.append(f"Queue items: {len(q)} (logistic-regression queue {sum(i['in_lr'] for i in q)}, kNN queue {sum(i['in_knn'] for i in q)}); "
             + ", ".join(f"{k} {v}" for k, v in sorted(Counter(i['truth'] for i in q).items())) +
             f". Debris: {sum(i['truth'] == 'debris' for i in items.values())} pasted objects, "
             f"{sum(i['truth'] == 'control' for i in items.values())} controls.")
    L.append("")
    runs = [(f"Qwen3-VL-{z}, MLX 4-bit on the Mac, 4 separate images", RUN / f"{z}.jsonl") for z in ("8B", "4B")]
    runs += [(f"Qwen3-VL-{z}, MLX 4-bit on the Mac, {v} collage", RUN / f"{z}_{v}.jsonl") for z in ("8B", "4B") for v in VIEWS]
    vname = {"sep": "4 separate images", "c3": "one 2x2 collage (same 3 frames)", "c8": "one 3x3 collage (8 frames)"}
    runs += [(f"{f.stem.split('_')[0]}, full precision on a Colab L4, {vname[f.stem.split('_')[1]]}", f)
             for f in sorted((RUN / "colab").glob("*_*.jsonl"))]
    runs = [(n, f) for n, f in runs if f.exists()]
    summary = ["## Summary", "", "| Model and input | Real items kept | False items dropped | Events added beyond YOLO (of 14) | "
               "Debris kept / named | Controls kept | Seconds per item |", "|---|---|---|---|---|---|---|"]
    L.append("<<SUMMARY>>")
    for label, p in runs:
        R = {}
        for x in p.read_text().splitlines():
            x = json.loads(x); R[x["id"]] = x
        sec = np.median([x["seconds"] for x in R.values()])
        qi = [i for i in q if i["id"] in R]
        real = [i for i in qi if i["truth"] == "real"]; false = [i for i in qi if i["truth"] == "false"]
        dbr = [k for k, i in items.items() if i["truth"] == "debris" and k in R]; ctl = [k for k, i in items.items() if i["truth"] == "control" and k in R]
        ev = {s_ for i in real if R[i["id"]]["category"] in KEEP for s_ in i["seg_idx"]}
        summary.append(f"| {label} ({len(R)} items) | {sum(R[i['id']]['category'] in KEEP for i in real)}/{len(real)} | "
                       f"{sum(R[i['id']]['category'] not in KEEP for i in false)}/{len(false)} | {len(ev)} | "
                       f"{sum(R[k]['category'] in KEEP for k in dbr)}/{sum(R[k]['category'] == 'E' for k in dbr)} of {len(dbr)} | "
                       f"{sum(R[k]['category'] in KEEP for k in ctl)}/{len(ctl)} | {sec:.0f} |")
        L += [f"## {label} ({len(R)} items, median {sec:.0f} s per item)", "",
              "### Categories by truth", "", "| Truth | n | " + " | ".join("ABCDEF") + " | none | Kept (A, B, E) |", "|---|---|" + "---|" * 8]
        for tr in ("real", "false", "unlabelled", "debris", "control"):
            ids = [k for k, i in items.items() if i["truth"] == tr and k in R]
            if not ids:
                continue
            c = Counter(R[k]["category"] for k in ids)
            kept = sum(R[k]["category"] in KEEP for k in ids)
            L.append(f"| {tr} | {len(ids)} | " + " | ".join(str(c.get(x, 0)) for x in "ABCDEF") + f" | {c.get(None, 0)} | {kept} ({kept / len(ids):.0%}) |")
        L += ["", "### The queue after the VLM filter (Track 1)", "",
              "| Queue | Items / h before → after | Real items kept | False items dropped | Unlabelled kept | Events added beyond YOLO before → after |",
              "|---|---|---|---|---|---|"]
        for name, key in (("logistic regression (published)", "in_lr"), ("kNN k=50, 0.6", "in_knn"), ("union", None)):
            ids = [i["id"] for i in q if (key is None or i[key]) and i["id"] in R]
            kept = [k for k in ids if R[k]["category"] in KEEP]
            real = [k for k in ids if items[k]["truth"] == "real"]; false = [k for k in ids if items[k]["truth"] == "false"]
            unl = [k for k in ids if items[k]["truth"] == "unlabelled"]
            ev_b = {s for k in real for s in items[k]["seg_idx"]}; ev_a = {s for k in real if k in kept for s in items[k]["seg_idx"]}
            L.append(f"| {name} | {len(ids) / hours:.1f} → {len(kept) / hours:.1f} | {sum(k in kept for k in real)}/{len(real)} | "
                     f"{sum(k not in kept for k in false)}/{len(false)} | {sum(k in kept for k in unl)}/{len(unl)} | "
                     f"{len(ev_b)} → {len(ev_a)} |")
        dbr = [k for k, i in items.items() if i["truth"] == "debris" and k in R]
        L += ["", "### Pasted debris", "", "| Object | Night / day | Called E (object) | Kept (A, B, E) |", "|---|---|---|---|"]
        for obj in sorted({items[k]["object"] for k in dbr}):
            ids = [k for k in dbr if items[k]["object"] == obj]
            L.append(f"| {obj} | {len(ids)} | {sum(R[k]['category'] == 'E' for k in ids)} | {sum(R[k]['category'] in KEEP for k in ids)} |")
        L += ["", "### Every queue item", "", "| Item | Recording | Seconds | Truth | Clips | Category | Description |", "|---|---|---|---|---|---|---|"]
        for i in q:
            if i["id"] not in R:
                continue
            d = re.sub(r"\s+", " ", R[i["id"]]["text"].split("DESCRIPTION:")[-1].split("CATEGORY")[0]).strip().replace("|", "/")
            L.append(f"| {i['id']} | {i['recording']} | {i['start']:.0f}–{i['end']:.0f} | {i['truth']} | {', '.join(c.split(':')[1] for c in i['clips'])} | "
                     f"{R[i['id']]['category']} | {d[:220]} |")
        L.append("")
    text = "\n".join(L).replace("<<SUMMARY>>", "\n".join(summary) + "\n")
    out = HERE / "queue_review_results.md"
    old = out.read_text() if out.exists() else ""
    notes = "\n## What it shows" + old.split("\n## What it shows", 1)[1] if "\n## What it shows" in old else ""
    out.write_text(text + "\n" + notes)          # keep the hand-written conclusions
    print(text[:6000])
    return 0


if __name__ == "__main__":
    if "--prepare" in ARGS:
        raise SystemExit(prepare())
    if "--collage" in ARGS:
        raise SystemExit(collage())
    if "--run" in ARGS:
        raise SystemExit(run(ARGS[ARGS.index("--run") + 1], ARGS[ARGS.index("--view") + 1] if "--view" in ARGS else None))
    raise SystemExit(score())
