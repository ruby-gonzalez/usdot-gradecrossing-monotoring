"""Track 2 (crossing OCCUPIED): hand-labelled ground truth, one frame per second.

Six 100-s windows (both crossings; day, dusk, night), start chosen at random (seed 7, not around known events).
Each frame is shown with the redrawn zones (data/zones_v2: rail zone red, too-close areas orange/green). The labeller
answers, per frame: is any part of anything (vehicle, person, bicycle, object) inside the coloured areas? No guesses are
pre-filled (the labels are used to check the detectors).

    .venv-vjepa/bin/python experiments/occupancy/make_gt_page.py
Writes data/occupancy_gt/label.html (+ frames/); the page saves occupancy_labels.json
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "occupancy_gt"
WINDOWS = ["10th_DSCF0311", "10th_DSCF0344", "10th_DSCF0302", "bicentennial_DSCF0022", "bicentennial_DSCF0383", "bicentennial_DSCF0064"]
LENGTH, W, H = 100, 960, 540

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Crossing occupancy labels</title>
<style>
:root { --bg:#f4f5f7; --ink:#1f2933; --muted:#616e7c; --occ:#c62828; --clear:#2e7d32; --uns:#6a4fb8; --line:#d5dbe1; }
* { box-sizing: border-box; }
body { margin:0; font:14px/1.45 -apple-system, "Segoe UI", Arial, sans-serif; background:var(--bg); color:var(--ink); }
header { display:flex; flex-wrap:wrap; gap:12px; align-items:center; padding:10px 16px; background:#fff; border-bottom:1px solid var(--line); }
h1 { font-size:16px; margin:0 8px 0 0; }
.bar { flex:1 1 200px; height:8px; background:#e4e7eb; border-radius:4px; overflow:hidden; } .bar div { height:100%; background:#1d5c96; width:0; }
button { font:inherit; padding:6px 12px; border:1px solid var(--line); border-radius:6px; background:#fff; cursor:pointer; }
button.primary { background:#1d5c96; color:#fff; border-color:#1d5c96; }
main { max-width:1000px; margin:12px auto; padding:0 16px; }
.frame { position:relative; background:#000; border-radius:6px; overflow:hidden; }
.frame img { display:block; width:100%; height:auto; }
.badge { position:absolute; top:8px; right:8px; padding:4px 10px; border-radius:4px; color:#fff; font-weight:600; }
.meta { color:var(--muted); margin:8px 0; }
.keys { display:flex; flex-wrap:wrap; gap:8px; margin:8px 0; }
.keys button { flex:1 1 150px; font-size:15px; }
.keys .o { border-color:var(--occ); color:var(--occ); } .keys .c { border-color:var(--clear); color:var(--clear); } .keys .u { border-color:var(--uns); color:var(--uns); }
.strip { display:flex; flex-wrap:wrap; gap:2px; margin-top:10px; }
.strip span { width:8px; height:14px; background:#cfd6dd; cursor:pointer; } .strip span.cur { outline:2px solid #000; }
.intro { background:#fff; border:1px solid var(--line); border-radius:6px; padding:10px 14px; margin-bottom:10px; }
kbd { border:1px solid #bbb; border-bottom-width:2px; border-radius:3px; padding:0 4px; font-size:12px; background:#fafafa; }
</style></head><body>
<header><h1>Is the crossing occupied?</h1><span id="count"></span><div class="bar"><div id="bar"></div></div>
<button id="toggle">Hide zones (H)</button><button id="save" class="primary">Save labels (.json)</button></header>
<main>
<div class="intro">For each frame: is <b>any part of anything</b> (a vehicle, a person, a bicycle, an object) <b>inside the coloured areas</b>
(red = rail zone, orange/green = too-close areas)? Moving or stopped does not matter. Shadows and reflections do not count.
Keys: <kbd>1</kbd> occupied, <kbd>2</kbd> clear, <kbd>3</kbd> unsure (then it moves on), <kbd>←</kbd>/<kbd>→</kbd> previous/next,
<kbd>H</kbd> hide/show the zones. Answers are kept in this browser; press <b>Save labels</b> when done (you can stop and continue later).</div>
<div class="frame"><img id="img" alt="frame"><div id="badge" class="badge"></div></div>
<div class="meta" id="meta"></div>
<div class="keys"><button class="o" data-v="occupied"><kbd>1</kbd> Occupied</button><button class="c" data-v="clear"><kbd>2</kbd> Clear</button>
<button class="u" data-v="unsure"><kbd>3</kbd> Unsure</button></div>
<div class="strip" id="strip"></div>
</main>
<script>
const ITEMS = __ITEMS__;
const KEY = "occupancy-gt-v1";
let state = {}; try { state = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) {} };
let i = ITEMS.findIndex(x => !state[x.id]); if (i < 0) i = 0;
let showZones = true;
const col = {occupied: "var(--occ)", clear: "var(--clear)", unsure: "var(--uns)"};
function show() {
  const x = ITEMS[i];
  document.getElementById("img").src = showZones ? x.img : x.raw;
  document.getElementById("meta").textContent = `${i + 1} / ${ITEMS.length} · ${x.recording.replace("_", " · ")} · ${x.lighting} · t = ${Math.floor(x.t / 60)}:${String(Math.round(x.t % 60)).padStart(2, "0")} (window ${x.window})`;
  const s = state[x.id]; const b = document.getElementById("badge");
  b.textContent = s ? s : ""; b.style.display = s ? "block" : "none"; b.style.background = s ? col[s] : "";
  const n = ITEMS.filter(y => state[y.id]).length;
  document.getElementById("count").textContent = `${n} / ${ITEMS.length} labelled`;
  document.getElementById("bar").style.width = `${100 * n / ITEMS.length}%`;
  document.querySelectorAll(".strip span").forEach((e, k) => { e.className = k === i ? "cur" : ""; const v = state[ITEMS[k].id]; e.style.background = v ? col[v] : "#cfd6dd"; });
  const nxt = ITEMS[i + 1]; if (nxt) { new Image().src = showZones ? nxt.img : nxt.raw; }
}
function label(v) { state[ITEMS[i].id] = v; save(); if (i < ITEMS.length - 1) i++; show(); }
document.querySelectorAll(".keys button").forEach(b => b.onclick = () => label(b.dataset.v));
const strip = document.getElementById("strip");
ITEMS.forEach((x, k) => { const s = document.createElement("span"); s.title = `${x.recording} t=${x.t}`; s.onclick = () => { i = k; show(); }; strip.appendChild(s); });
document.addEventListener("keydown", e => {
  if (e.key === "1") label("occupied"); else if (e.key === "2") label("clear"); else if (e.key === "3") label("unsure");
  else if (e.key === "ArrowLeft") { i = Math.max(0, i - 1); show(); } else if (e.key === "ArrowRight") { i = Math.min(ITEMS.length - 1, i + 1); show(); }
  else if (e.key.toLowerCase() === "h") { showZones = !showZones; show(); }
});
document.getElementById("toggle").onclick = () => { showZones = !showZones; show(); };
document.getElementById("save").onclick = () => {
  const out = ITEMS.filter(x => state[x.id]).map(x => ({id: x.id, recording: x.recording, t: x.t, label: state[x.id]}));
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([JSON.stringify({labels: out}, null, 1)], {type: "application/json"}));
  a.download = "occupancy_labels.json"; a.click();
};
show();
</script></body></html>
"""


def main() -> int:
    (OUT / "frames").mkdir(parents=True, exist_ok=True)
    rec_info = {r["recording"]: r for r in csv.DictReader(open(ROOT / "data" / "railway_crossing_stops_v2" / "annotations" / "recordings.csv"))}
    rng = np.random.default_rng(7)
    items = []
    for wi, rec in enumerate(WINDOWS, 1):
        dur = float(rec_info[rec]["duration_s"])
        start = float(np.round(rng.uniform(15, dur - LENGTH - 5)))
        z = json.loads((ROOT / "data" / "zones_v2" / f"{rec}.json").read_text())
        s = W / 1280
        polys = [(np.round(np.float32(z["rail"]) * s).astype(np.int32), (40, 40, 230))] + \
                [(np.round(np.float32(p) * s).astype(np.int32), c) for p, c in zip(z["approach"], [(0, 150, 255), (40, 190, 40), (255, 130, 0)])]
        site, name = rec.split("_", 1)
        cap = cv2.VideoCapture(str(ROOT / "data" / "railwayvids" / site / "unclipped" / f"{name}.MP4"))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        for k in range(LENGTH):
            t = start + k
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
            ok, f = cap.read()
            if not ok:
                continue
            f = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)
            iid = f"{rec}_{t:.0f}"
            cv2.imwrite(str(OUT / "frames" / f"{iid}_raw.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 85])
            over = f.copy()
            for p, c in polys:
                cv2.fillPoly(over, [p], c)
            g = cv2.addWeighted(over, 0.18, f, 0.82, 0)
            for p, c in polys:
                cv2.polylines(g, [p], True, c, 2, cv2.LINE_AA)
            cv2.imwrite(str(OUT / "frames" / f"{iid}.jpg"), g, [cv2.IMWRITE_JPEG_QUALITY, 85])
            items.append({"id": iid, "recording": rec, "t": float(t), "window": wi, "lighting": rec_info[rec]["lighting"],
                          "img": f"frames/{iid}.jpg", "raw": f"frames/{iid}_raw.jpg"})
        print(f"window {wi}: {rec} {start:.0f}-{start + LENGTH:.0f} s ({rec_info[rec]['lighting']})", flush=True)
    (OUT / "items.json").write_text(json.dumps(items, indent=1))
    (OUT / "label.html").write_text(PAGE.replace("__ITEMS__", json.dumps(items)))
    print(f"{len(items)} frames -> {OUT / 'label.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
