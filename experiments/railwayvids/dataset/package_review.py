"""Self-contained copy of the two review pages for labelling on another computer.

Each item gets its own short video (item start - 2 s to end + 2 s, 854x480, H.264), so the full recordings are not
needed. The saved labels keep the original recording times, exactly like the pages on this machine.

    .venv/bin/python experiments/railwayvids/dataset/package_review.py               # first batch (59 + 164)
    .venv/bin/python experiments/railwayvids/dataset/package_review.py --set e30     # V-JEPA candidates (E30, 38)
    .venv/bin/python experiments/railwayvids/dataset/package_review.py --set david   # David v2 alerts (E31, 139)
    .venv/bin/python experiments/railwayvids/dataset/package_review.py --set v5      # E42 page for dataset v5 (103)
Writes data/review_package[_e30]/ and the matching .zip
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"
WORK = DATA / "railwayvids_work"
PKG = DATA / "review_package"
FF = imageio_ffmpeg.get_ffmpeg_exe()
PAGES = {"review_near_unspecified": "1_near_clips_59", "review_unlabelled": "2_new_flagged_164"}

README = """Railway crossing review: how to label
=====================================

Two pages, each in its own folder. Open the folder and double-click index.html (use Chrome or Safari).

1_near_clips_59      Clips already labelled "near" (a vehicle stopped near the tracks) but without detail.
                     For each, choose: 1 = on the tracks, 2 = too close (stopped past the stop line, next to the
                     rails), 3 = safe (waiting behind the stop line, or on another road), 4 = unsure.
                     Please do this one first.

2_new_flagged_164    Moments our detectors flagged that are not labelled yet; the most promising are first.
                     Choose: 1 = a vehicle stopped on the tracks for more than 3 s, 2 = stopped near but not on
                     (please add a short note: "beyond the stop line" or "behind the stop line"), 3 = moving / no
                     stop, 4 = unsure. The first ~45 matter most; the rest are optional.

On each item: look at the six frames (the yellow outline is the danger zone, the red box marks where something was
flagged), press Space or "Play snippet" to watch the video, then press 1-4. Optional notes go in the text box.
J / K move to the next / previous item.

Your answers are saved in the browser as you go, so you can close the page and continue later (same browser, same
folder). When finished, press "Save labels (.json)" on each page. Two files land in your Downloads folder:
near_relabel_labels.json and unlabelled_review_labels.json. Please add your name to the file names and send them back.

The videos show public roads with visible licence plates: keep this folder within the project and do not share it.
"""


README_E30 = """Railway crossing review: V-JEPA candidates (38 moments)
=====================================================

Open the folder 3_vjepa_candidates_38 and double-click index.html (use Chrome or Safari).

These are moments a new detector (V-JEPA, compared with known clear and normal-traffic views) flagged as possibly
dangerous, and that are not labelled yet. Highest scores first. "V-JEPA only" means our YOLO detector did not alarm there.

For each item choose: 1 = a vehicle stopped on the tracks for more than 3 s, 2 = stopped near but not on (please add a
short note: "past the stop line" or "behind the stop line"), 3 = moving / no stop, 4 = unsure.
Please also write a note if you see debris, a pedestrian or cyclist, or headlight glare.

Rule for "too close" (agreed after the last round): a vehicle that stands past the stop line, next to the rails, on
either side of the tracks, counts as too close, even when it is waiting for the cross-road light. Safe means waiting
behind the stop line, or driving / stopped on the cross road away from the rails.

On each item: look at the six frames (the yellow outline is the danger zone, the red box marks where something was
flagged), press Space or "Play snippet" to watch the video, then press 1-4. Optional notes go in the text box.
J / K move to the next / previous item.

Your answers are saved in the browser as you go, so you can close the page and continue later (same browser, same
folder). When finished, press "Save labels (.json)". The file vjepa_e30_review_labels.json lands in your Downloads
folder. Please add your name to the file name and send it back.

The videos show public roads with visible licence plates: keep this folder within the project and do not share it.
"""
README_DAVID = README_E30.replace("V-JEPA candidates (38 moments)", "David's new pipeline: alerts at unlabelled moments (139)") \
    .replace("3_vjepa_candidates_38", "4_david_v2_alerts_139") \
    .replace("These are moments a new detector (V-JEPA, compared with known clear and normal-traffic views) flagged as possibly\ndangerous, and that are not labelled yet. Highest scores first. \"V-JEPA only\" means our YOLO detector did not alarm there.",
             "These are alerts of David's new pipeline at moments that are not labelled yet. Vehicle alerts first, then debris\nalerts. Many will be normal traffic; please label them as moving. For debris alerts, note what is there (object, shadow,\nheadlights, rain, nothing).") \
    .replace("vjepa_e30_review_labels.json", "david_v2_review_labels.json")
README_V5 = """Railway crossing review for dataset v5: where the pipeline and the labels disagree (103 moments)
==============================================================================================

Open the folder 5_v5_disagreements_103 and double-click index.html (use Chrome or Safari). The page has a short
"How to label" box at the top; please read it once.

Each card is one moment, with a short video. In the video: red outline = the rail zone, orange = the too-close areas,
thin grey boxes = everything the detector sees, yellow box = the vehicle the card is about, and the time in the corner is
the time in the recording. There are four kinds of card (tabs at the top):

  UN  (34)  The pipeline raised an alarm and nothing is labelled at that moment. Label the vehicle in the yellow box.
  FA  (18)  The pipeline raised an alarm on a moment labelled safe. Label the vehicle in the yellow box. The existing
            label is shown on the card; if it is wrong, change it with the small menu under it.
  MI  (18)  Labelled on the tracks / too close, but the pipeline did not alarm. Confirm or correct the label. Many of
            these clips are short (4-5 s); if the vehicle stays longer, press "end = now" when it leaves.
  AR  (33)  Labelled on the tracks / too close, but the note says "On another road". Is the vehicle really near the rails?

How to answer: play the video (1x / 2x / 4x buttons), click one label (on the tracks: full / partly / slow; too close:
past the stop line / exit side; safe: behind the stop line / moving / brief stop / cross road; or object, no vehicle,
unsure). Start / end: press "start = now" when the vehicle stops and "end = now" when it leaves (the boxes show the
pipeline's guess; change them only if they are clearly off). Tags and the note are optional; please tick "box covers 2+
vehicles" or "different vehicles pass" when the yellow box is not one standing vehicle.

Rule for "too close" (same as before): a vehicle that stands past the stop line, next to the rails, on either side of
the tracks, is too close, even when it is waiting for the cross-road light; standing ON the stop line = too close + tag
"on the stop line". Safe = waiting behind the stop line, driving through, a stop under 3 s, or the cross road away from
the rails.

Your answers are saved in the browser as you go: you can close the page and continue later (same browser, same folder).
"not done only" hides finished cards. Type your name at the top right. When finished, press "Download labels": the file
v5_review_labels.json lands in your Downloads folder. Please add your name to the file name and send it back.
(To continue on another computer: Download labels there, then "Load labels" on the new one.)

The videos show public roads with visible licence plates: keep this folder within the project and do not share it.
"""


def package_v5() -> int:
    src = DATA / "best_pipeline" / "label_v5"; pkg = DATA / "review_package_v5"; dst = pkg / "5_v5_disagreements_103"
    cases = json.loads((src / "cases.json").read_text())
    assert len(cases) == 103, len(cases)
    dst.mkdir(parents=True, exist_ok=True)
    (pkg / "README.txt").write_text(README_V5)
    shutil.copy2(src / "index.html", dst / "index.html")
    (dst / "clips").mkdir(exist_ok=True)
    for c in cases:                                     # only the clips of the current cases
        for ext in (".mp4", ".jpg"):
            f = src / "clips" / f"{c['id']}{ext}"
            if not (dst / "clips" / f.name).exists():
                os.link(f, dst / "clips" / f.name)
    zip_path = shutil.make_archive(str(pkg), "zip", root_dir=str(pkg.parent), base_dir=pkg.name)
    size = sum(f.stat().st_size for f in pkg.rglob("*") if f.is_file()) / 1e6
    print(f"{len(cases)} cases; folder {size:.0f} MB; zip {Path(zip_path).stat().st_size / 1e6:.0f} MB -> {zip_path}")
    return 0


SETS = {"first": (PAGES, "review_package", README),
        "david": ({"review_david_v2": "4_david_v2_alerts_139"}, "review_package_david_v2", README_DAVID),
        "e30": ({"review_vjepa_e30": "3_vjepa_candidates_38"}, "review_package_e30", README_E30)}


def cut(src: Path, a: float, b: float, dst: Path) -> None:
    if dst.exists():
        return
    subprocess.run([FF, "-y", "-loglevel", "error", "-ss", f"{a:.2f}", "-i", str(src), "-t", f"{b - a:.2f}",
                    "-vf", "scale=854:480", "-c:v", "libx264", "-preset", "veryfast", "-crf", "27",
                    "-pix_fmt", "yuv420p", "-an", "-movflags", "+faststart", str(dst)], check=True)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=sorted(SETS) + ["v5"], default="first")
    which = ap.parse_args().set
    if which == "v5":
        return package_v5()
    pages, pkg_name, readme = SETS[which]
    PKG = DATA / pkg_name
    PKG.mkdir(parents=True, exist_ok=True)
    (PKG / "README.txt").write_text(readme)
    jobs = []
    for src_dir, name in pages.items():
        src, dst = WORK / src_dir, PKG / name
        (dst / "clips").mkdir(parents=True, exist_ok=True)
        if (dst / "img").exists():
            shutil.rmtree(dst / "img")
        shutil.copytree(src / "img", dst / "img")
        cands = json.loads((src / "candidates.json").read_text())
        page = (src / "index.html").read_text()
        for c in cands:
            site, rec = c["recording"].split("_", 1)
            a = max(0.0, c["start"] - 2.0); b = c["end"] + 2.0
            jobs.append((DATA / "railwayvids" / site / "unclipped" / f"{rec}.MP4", a, b, dst / "clips" / f"{c['id']}.mp4"))
            c["video"] = f"clips/{c['id']}.mp4"; c["voff"] = round(a, 2)
        start = page.index("const CANDS = ") + len("const CANDS = ")
        end = page.index(";\n", start)
        page = page[:start] + json.dumps(cands) + page[end:]
        # play the item's own clip: shift times by the clip's offset in the recording
        page = page.replace("const a = Math.max(0, c.start - 2), b = c.end + 2;",
                            "const off = c.voff || 0, a = Math.max(0, c.start - 2 - off), b = c.end + 2 - off;")
        page = page.replace("v.src = `${c.video}#t=${a.toFixed(1)},${b.toFixed(1)}`;", "v.src = c.video;")
        assert "c.voff" in page and "v.src = c.video;" in page
        (dst / "index.html").write_text(page)
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda j: cut(*j), jobs))
    zip_path = shutil.make_archive(str(PKG), "zip", root_dir=str(PKG.parent), base_dir=PKG.name)
    size = sum(f.stat().st_size for f in PKG.rglob("*") if f.is_file()) / 1e6
    print(f"{len(jobs)} clips; folder {size:.0f} MB; zip {Path(zip_path).stat().st_size / 1e6:.0f} MB -> {zip_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
