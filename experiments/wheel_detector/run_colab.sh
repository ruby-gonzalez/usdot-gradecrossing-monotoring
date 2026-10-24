#!/bin/bash
# E37 driver: train the wheel detector on Colab and fetch everything back. Colab can reclaim the VM at any time (it
# did, twice, on an A100), so every 2 minutes the latest checkpoint, results and log are downloaded, and a lost session
# is replaced by a new one that resumes from the last checkpoint (up to 4 attempts). Run from occupancy-monitor/.
set -u
C=.venv-colab/colab; GPU=${GPU:-L4}; OUTD=data/wheels/yolo; mkdir -p "$OUTD" weights
printf 'import subprocess\nsubprocess.Popen("nohup python /content/train_wheels_colab.py > /content/wheels_train.log 2>&1 &", shell=True)\n' > "$OUTD/launch.py"
printf 'import os\nt = open("/content/wheels_train.log").read() if os.path.exists("/content/wheels_train.log") else ""\nprint("STATE", "INFERENCE DONE" in t, "TRAINING DONE" in t, os.path.exists("/content/out/yolo_wheels/weights/last.pt"))\n' > "$OUTD/state.py"
for attempt in 1 2 3 4; do
  S=wheels37_$attempt
  echo "attempt $attempt on $GPU"
  $C new -s $S --gpu $GPU || { sleep 60; continue; }
  $C install -s $S ultralytics
  for f in data/wheels/parts/crops.part.*; do $C upload -s $S "$f" "/content/$(basename "$f")"; done
  $C upload -s $S experiments/wheel_detector/train_wheels_colab.py /content/train_wheels_colab.py
  [[ -f weights/yolo11s_wheels_oi_last.pt ]] && $C upload -s $S weights/yolo11s_wheels_oi_last.pt /content/resume_last.pt
  $C exec -s $S -f "$OUTD/launch.py"
  while true; do
    sleep 120
    st=$($C exec -s $S -f "$OUTD/state.py" 2>&1 | grep STATE)
    echo "$(date +%H:%M) ${st:-no reply}"
    if [[ -z "$st" ]]; then
      sleep 30; st=$($C exec -s $S -f "$OUTD/state.py" 2>&1 | grep STATE)    # one retry before giving up on the VM
      [[ -z "$st" ]] && { echo "SESSION LOST"; $C stop -s $S >/dev/null 2>&1; break; }
    fi
    $C download -s $S /content/wheels_train.log "$OUTD/train.log" >/dev/null 2>&1
    $C download -s $S /content/out/yolo_wheels/results.csv "$OUTD/results.csv" >/dev/null 2>&1
    [[ "$st" == *"True" ]] && $C download -s $S /content/out/yolo_wheels/weights/last.pt weights/yolo11s_wheels_oi_last.pt >/dev/null 2>&1
    if [[ "$st" == *"STATE True"* ]]; then
      $C download -s $S /content/detections_yolo.json data/wheels/detections_yolo.json
      $C download -s $S /content/out/yolo_wheels/weights/best.pt weights/yolo11s_wheels_oi.pt
      $C stop -s $S; echo FINISHED; exit 0
    fi
  done
done
echo GAVE UP
