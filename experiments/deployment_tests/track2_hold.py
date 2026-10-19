"""Tier 2 #11a: Track 2 alert held after it would end (flicker), YOLO box bottoms (yolo_foot5), all 3.8 h.

Alert = occupied >= 3 s, gaps <= 2 s (as before); then each alert is kept on for `hold` more seconds after it would end.
Scored against the verified Track 2 truth (truth_v1). Fragmentation = predicted alert episodes per caught truth episode.

    .venv-vjepa/bin/python experiments/deployment_tests/track2_hold.py
Writes experiments/deployment_tests/track2_hold_results.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.argv = [sys.argv[0]]
sys.path.insert(0, str(ROOT / "experiments" / "occupancy"))
import eval_occupancy as E  # noqa: E402

A = E.A


def episodes(x):
    out, s = [], None
    for i, v in enumerate(x):
        if v and s is None:
            s = i
        if not v and s is not None:
            out.append((s, i - 1)); s = None
    if s is not None:
        out.append((s, len(x) - 1))
    return out


def main() -> int:
    truth = json.loads((ROOT / "data" / "occupancy_gt" / "truth_v1.json").read_text())
    recs = sorted(truth)
    per = {}
    for r in recs:
        mask = E.area_mask(r)
        fr = json.loads((A.WORK / "yolo_full" / f"{r}.json").read_text())["frames"]
        ft = np.array([f["t"] for f in fr])
        t = np.array(truth[r]["t"], float)
        flag = np.zeros(len(t), bool)
        for k, x in enumerate(t):
            i = int(np.argmin(np.abs(ft - x)))
            if abs(ft[i] - x) > 0.25:
                continue
            for x1, y1, x2, y2, cls, conf in fr[i]["boxes"]:
                fy1 = y2 - 0.25 * (y2 - y1)
                sl = mask[int(max(0, fy1)):int(min(720, max(fy1 + 1, y2))), int(max(0, x1)):int(min(1280, max(x1 + 1, x2)))]
                if sl.size and (sl > 0).mean() >= 0.05:
                    flag[k] = True; break
        occ = np.array([0 if v is None else v for v in truth[r]["occ"]], bool)
        per[r] = (t, E.alert_seq(t, occ), E.alert_seq(t, flag))
    hours = sum(len(v[0]) for v in per.values()) / 3600
    L = ["# Tier 2 #11a: holding the Track 2 alert (YOLO box bottoms, all 3.8 h, verified truth)", "",
         "| Hold after the alert would end | Alerts / h | Alert time covered | False alert time (min/h) | Truth episodes caught | Alerts per caught episode |",
         "|---|---|---|---|---|---|"]
    for hold in (0, 2, 5, 10, 20):
        n = cov = tot = fa = 0; caught = frag = neps = 0
        for r, (t, ya, pa) in per.items():
            pa = pa.copy()
            for a, b in episodes(pa):
                pa[b:min(len(pa), b + 1 + hold)] = True
            n += len(episodes(pa)); cov += (ya & pa).sum(); tot += ya.sum(); fa += (~ya & pa).sum()
            pe = episodes(pa)
            for a, b in episodes(ya):
                neps += 1
                k = sum(1 for x, y in pe if x <= b and y >= a)
                caught += k > 0; frag += k
        L.append(f"| {hold} s | {n / hours:.0f} | {cov / tot:.0%} | {fa / 60 / hours:.1f} | {caught / neps:.0%} ({neps}) | "
                 f"{frag / max(1, caught):.2f} |")
    text = "\n".join(L)
    print(text)
    (HERE / "track2_hold_results.md").write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
