#!/bin/bash
# Re-score the Track 1 follow-ups on the hand-drawn zones (E39 baseline: rail zone + >= 10% of the footprint in a
# too-close area). Each writes <result>_drawn.md next to its original. Run from occupancy-monitor/.
set -e
export RCS_DATASET=railway_crossing_stops_v4 RCS_ZONES=drawn RCS_CLOSE=area RCS_AREA_THR=0.10 RCS_OUT_TAG=_drawn
P=.venv-vjepa/bin/python
$P experiments/deployment_tests/confidence_levels.py
$P experiments/deployment_tests/check_queue_models.py
$P experiments/railwayvids/geometry/fix4_wheels.py --score --tag _drawn
$P experiments/railwayvids/geometry/fix4_wheels.py --score --dets detections_yolo.json --tag _yolo_drawn --thrs 0.25,0.4,0.55
$P experiments/railwayvids/geometry/fix5_box3d.py --score-only
$P experiments/railwayvids/geometry/flow_stillness.py --score
echo RESCORE DONE
