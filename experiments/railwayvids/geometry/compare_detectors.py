"""Side-by-side comparison of detector variants (run evaluate_policies.py per variant first).

    for d in detections detections_n960_stab detections_m1280 detections_m1280_stab; do
        .venv-vjepa/bin/python experiments/railwayvids/geometry/evaluate_policies.py --detections $d; done
    .venv-vjepa/bin/python experiments/railwayvids/geometry/compare_detectors.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
sys.argv = [sys.argv[0]]
sys.path.insert(0, str(HERE))
from evaluate_policies import CLOSE_GRID, rule_v2  # noqa: E402

VARIANTS = [("detections", "YOLO11n 960 px"), ("detections_n960_stab", "YOLO11n 960 px + stabilised"),
            ("detections_m1280", "YOLO11m 1280 px"), ("detections_m1280_stab", "YOLO11m 1280 px + stabilised")]


def learned(txt: str, task: str) -> str:
    block = txt.split(f"== {task}")[1].split("==")[0]
    m = re.search(r"learned: gradient boosting, unseen recording\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", block)
    return f"F1 {float(m.group(4)):.2f} / rec {float(m.group(2)):.2f} / FA {float(m.group(6)):.2f}" if m else "-"


def main() -> int:
    lines = [f"{'detector':32s} | {'merged: geometry v2 (cross-site thr)':38s} | {'on-track: geometry v2':26s} | "
             f"{'merged recall: night / storm / shake':36s} | {'learned GB merged':28s} | learned GB on-track"]
    for det, name in VARIANTS:
        suffix = "" if det == "detections" else f"_{det.replace('detections_', '')}"
        fp, tp = HERE / f"policy_features{suffix}.json", HERE / f"policy_results{suffix}.txt"
        if not fp.exists():
            lines.append(f"{name:32s} | (not run yet)")
            continue
        d = json.loads(fp.read_text())
        cls = np.array([x["cls"] for x in d]); site = np.array([x["site"] for x in d])
        y = np.isin(cls, ["on_track", "too_close"])
        pred = np.zeros(len(d), bool); chosen = {}
        for test in ("10th", "bicentennial"):
            tr = site != test
            best = max(CLOSE_GRID, key=lambda t: f1_score(y[tr], [rule_v2(d[i]["clusters"], t)[0] for i in np.where(tr)[0]]))
            chosen[test] = best
            for i in np.where(~tr)[0]:
                pred[i] = rule_v2(d[i]["clusters"], best)[0]
        f1m = f1_score(y, pred); rec = pred[y].mean(); fa = pred[~y].mean()
        yo = cls == "on_track"; po = np.array([rule_v2(x["clusters"], None)[0] for x in d])
        cond = []
        for tag in ("night", "severe_weather", "camera_shake"):
            m = np.array([tag in x["tags"].split(";") or x["lighting"] == tag for x in d]) & y
            cond.append(f"{pred[m].sum()}/{m.sum()}")
        txt = tp.read_text()
        lines.append(f"{name:32s} | F1 {f1m:.2f} / rec {rec:.2f} / FA {fa:.2f} thr {sorted(set(chosen.values()))} | "
                     f"F1 {f1_score(yo, po):.2f} / rec {po[yo].mean():.2f} / FA {po[~yo].mean():.2f} | "
                     f"{' / '.join(cond):36s} | {learned(txt, 'merged: ALARM = on track OR too close'):28s} | "
                     f"{learned(txt, 'three-level: ALARM = on track')}")
    text = "\n".join(lines)
    print(text)
    (HERE / "detector_comparison.txt").write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
