"""E5: how well does the V-JEPA persistence score separate the reviewer's labels on the 235
reviewed candidates of the continuous scan?

    .venv-vjepa/bin/python experiments/railwayvids/candidate_score_analysis.py
Writes experiments/railwayvids/candidate_score_results.txt
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
rev = json.loads((HERE / "dataset" / "reviewer_labels_v1.json").read_text())["labels"]
lab = np.array([x["label"] for x in rev]); s = np.array([x["score"] for x in rev])
dur = np.array([x["end"] - x["start"] for x in rev])
lines = [f"reviewed candidates: {len(rev)}  labels: {dict(collections.Counter(lab))}", ""]
for name, pos, neg in [("stop vs moving", "stop", "moving"), ("stop vs near", "stop", "near"),
                       ("near vs moving", "near", "moving")]:
    m = (lab == pos) | (lab == neg)
    lines.append(f"AUC {name:15s}  V-JEPA score {roc_auc_score(lab[m] == pos, s[m]):.2f}   "
                 f"candidate duration {roc_auc_score(lab[m] == pos, dur[m]):.2f}")
lines += ["", f"share of candidates that are on-track stops: {np.mean(lab == 'stop'):.2f}; "
              f"on-track or near: {np.mean(np.isin(lab, ['stop', 'near'])):.2f}", ""]
for thr in (0.25, 0.30, 0.35, 0.40):
    m = s >= thr
    lines.append(f"threshold {thr:.2f}: {m.sum():3d} candidates, on-track share {np.mean(lab[m] == 'stop'):.2f}, "
                 f"on-track+near {np.mean(np.isin(lab[m], ['stop', 'near'])):.2f}, "
                 f"keeps {(lab[m] == 'stop').sum()}/{(lab == 'stop').sum()} on-track stops")
text = "\n".join(lines)
print(text)
(HERE / "candidate_score_results.txt").write_text(text + "\n")
