"""Turn the V-JEPA scan into stop candidates and a local review page.

A window is "persistent" when some zone patch has stayed different from the camera's
reference for 3 consecutive windows (~3 s): the score that separated the labelled
clips (AUC 0.99). Consecutive persistent windows (gaps <= 2 s) form one candidate.
Candidates overlapping your labelled clips are marked as already labelled.

    .venv/bin/python experiments/railwayvids/make_review.py [--threshold 0.25]

Writes data/railwayvids_work/review/index.html (open it in Chrome or Safari).
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "railwayvids"
WORK = ROOT / "data" / "railwayvids_work"
REVIEW = WORK / "review"
GRID, SIZE, PERSIST = 16, 256, 3


def zone_grid(rec: str) -> tuple[np.ndarray, np.ndarray]:
    poly = np.asarray(json.loads((WORK / "zones" / f"{rec}.json").read_text())["vertices"], np.float32)
    mask = np.zeros((720, 1280), np.uint8)
    cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 255)
    small = cv2.resize(mask, (SIZE, SIZE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    return small.reshape(GRID, SIZE // GRID, GRID, SIZE // GRID).mean(axis=(1, 3)) >= 0.3, poly


def candidates(rec: str, thr: float, merge_gap: int = 2) -> list[dict]:
    d = np.load(WORK / "scan" / f"{rec}.npz")
    t, dist = d["t"], d["dist"].astype(np.float32)
    zone, _ = zone_grid(rec)
    dz = dist[:, zone]                                         # (W, zone patches)
    if len(dz) < PERSIST:
        return []
    run = np.stack([dz[i:i + PERSIST].min(axis=0) for i in range(len(dz) - PERSIST + 1)])
    score = run.max(axis=1)
    active = np.where(score >= thr)[0]
    out, groups = [], []
    for w in active:
        if groups and w - groups[-1][-1] <= merge_gap + 1:
            groups[-1].append(w)
        else:
            groups.append([w])
    zi = np.argwhere(zone)
    for g in groups:
        g = np.array(g)
        best = g[score[g].argmax()]
        r, c = zi[run[best].argmax()]
        out.append({"recording": rec, "start": float(t[g[0]]) - 1.0, "end": float(t[min(g[-1] + PERSIST - 1, len(t) - 1)]) + 1.0,
                    "peak": float(score[g].max()), "patch": [int(r), int(c)], "peak_t": float(t[best])})
    return out


def known_labels() -> dict[str, list[tuple[float, float, str, str]]]:
    src = json.loads((ROOT / "experiments" / "railwayvids" / "clip_sources.json").read_text())
    out: dict[str, list] = {}
    dup = {f"bicentennial/normal/clip{k}.mp4" for k in (7, 8, 9, 10)}
    for r in src:
        if r["clip"] in dup:
            continue
        rec = r["source"].replace("/unclipped/", "_")[:-4]
        kind = "ontracks" if "/ontracks/" in r["clip"] else "normal"
        out.setdefault(rec, []).append((r["start_in_source"], r["start_in_source"] + r["duration"], kind, r["clip"]))
    return out


def frame_strip(rec: str, cand: dict, out: Path, n: int = 6) -> None:
    site, name = rec.split("_", 1)
    cap = cv2.VideoCapture(str(DATA / site / "unclipped" / f"{name}.MP4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    _, poly = zone_grid(rec)
    r, c = cand["patch"]
    px = (np.array([c, r]) * (1280 / GRID, 720 / GRID)).astype(int)
    tiles = []
    for t in np.linspace(cand["start"], cand["end"], n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(max(0, t) * fps))
        ok, f = cap.read()
        if not ok:
            continue
        cv2.polylines(f, [np.round(poly).astype(np.int32)], True, (0, 220, 255), 2, cv2.LINE_AA)
        cv2.rectangle(f, tuple(px), tuple(px + (80, 45)), (0, 0, 255), 3)
        f = cv2.resize(f, (320, 180), interpolation=cv2.INTER_AREA)
        cv2.putText(f, f"{int(t // 60)}:{t % 60:04.1f}", (5, 172), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(f)
    rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles) - len(tiles) % 3, 3)]
    cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])


def lighting(rec: str) -> str:
    img = cv2.imread(str(WORK / "refs" / f"{rec}.png"))
    sat = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1].mean()
    return "night" if sat < 12 else ("dusk" if img.mean() < 90 else "day")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.25)
    args = ap.parse_args()
    (REVIEW / "img").mkdir(parents=True, exist_ok=True)
    known = known_labels()
    cands = []
    for f in sorted((WORK / "scan").glob("*.npz")):
        cands += candidates(f.stem, args.threshold)
    for k, cnd in enumerate(sorted(cands, key=lambda x: (x["recording"], x["start"]))):
        cnd["id"] = f"c{k + 1:03d}"
        overl = [(a, b, kind, clip) for a, b, kind, clip in known.get(cnd["recording"], [])
                 if a < cnd["end"] and cnd["start"] < b]
        cnd["known"] = overl[0][2] if overl else None
        cnd["known_clip"] = overl[0][3] if overl else None
        cnd["lighting"] = lighting(cnd["recording"])
        site, name = cnd["recording"].split("_", 1)
        cnd["video"] = f"../../railwayvids/{site}/unclipped/{name}.MP4"
        frame_strip(cnd["recording"], cnd, REVIEW / "img" / f"{cnd['id']}.jpg")
    cands = sorted(cands, key=lambda x: x["id"])
    (REVIEW / "candidates.json").write_text(json.dumps(cands, indent=1))
    scanned = sorted(f.stem for f in (WORK / "scan").glob("*.npz"))
    missed = [(rec, a, b, clip) for rec, spans in known.items() for a, b, kind, clip in spans
              if kind == "ontracks" and rec in scanned
              and not any(c["recording"] == rec and c["start"] < b and a < c["end"] for c in cands)]
    page = (Path(__file__).parent / "review_template.html").read_text()
    page = page.replace("/*CANDIDATES*/[]", json.dumps(cands)).replace("/*THRESHOLD*/0", str(args.threshold))
    page = page.replace("/*MISSED*/[]", json.dumps(missed)).replace("/*SCANNED*/0", str(len(scanned)))
    (REVIEW / "index.html").write_text(page)
    n_known = sum(c["known"] is not None for c in cands)
    print(f"{len(cands)} candidates from {len(scanned)} recordings at threshold {args.threshold} "
          f"({n_known} overlap your labelled clips; {len(missed)} labelled stops not flagged)")
    print(f"open {REVIEW / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
