#!/bin/bash
# E38 driver: RAFT-large optical flow on a Colab L4 for all 23 recordings (5-fps copies + YOLO detections). Uploads one
# zip in 8 MB parts (retried, md5-checked), runs flow_stillness.py --flow raft per recording (skipping finished ones),
# downloads each result as it appears, and on a lost VM starts a new one that continues. Run from occupancy-monitor/.
set -u
C=.venv-colab/colab; GPU=${GPU:-L4}; W=data/flow/colab; P=$W/parts; mkdir -p "$P" data/flow/raft
if [[ ! -f "$W/flow.zip" ]]; then
  (cd data && zip -q -0 -r flow/colab/flow.zip flow/v5 railwayvids_work/yolo_full)
fi
[[ -f "$P/fz.part.aa" ]] || split -b 8m "$W/flow.zip" "$P/fz.part."
MD5=$(md5 -q "$W/flow.zip")
up() { for k in 1 2 3 4 5; do $C upload -s "$1" "$2" "$3" 2>&1 | grep -q "Uploaded" && return 0; sleep 5; done; echo "UPLOAD FAILED $2"; return 1; }
printf 'import subprocess, hashlib\nsubprocess.run("cd /content && cat fz.part.* > flow.zip", shell=True)\nprint("MD5", hashlib.md5(open("/content/flow.zip","rb").read()).hexdigest())\n' > "$W/join.py"
cat > "$W/worker.sh" <<'EOS'
cd /content && mkdir -p data && cd data && unzip -q -o ../flow.zip && cd /content
for r in $(ls data/railwayvids_work/yolo_full | sed 's/.json//'); do
  [ -f data/flow/raft/$r.json ] && continue
  FLOW_OUT=/content/data/flow FLOW_YOLO=/content/data/railwayvids_work/yolo_full python flow_stillness.py --flow raft $r
done
echo ALL DONE
EOS
printf 'import subprocess\nsubprocess.Popen("nohup bash /content/worker.sh > /content/flow.log 2>&1 &", shell=True)\n' > "$W/launch.py"
printf 'import os, glob\nt = open("/content/flow.log").read() if os.path.exists("/content/flow.log") else ""\nprint("STATE", "ALL DONE" in t, len(glob.glob("/content/data/flow/raft/*.json")), "Traceback" in t)\n' > "$W/state.py"
printf 'import glob, os\nprint("FILES", " ".join(sorted(os.path.basename(f) for f in glob.glob("/content/data/flow/raft/*.json"))))\n' > "$W/list.py"
printf 'import os\nos.makedirs("/content/data/flow/raft", exist_ok=True)\n' > "$W/mk.py"
for attempt in 1 2 3 4; do
  S=flow_$attempt; echo "attempt $attempt on $GPU"
  $C new -s $S --gpu $GPU || { sleep 60; continue; }
  ok=1
  for f in "$P"/fz.part.*; do up $S "$f" "/content/$(basename "$f")" || ok=0; done
  up $S experiments/railwayvids/geometry/flow_stillness.py /content/flow_stillness.py || ok=0
  up $S "$W/worker.sh" /content/worker.sh || ok=0
  got=$($C exec -s $S -f "$W/join.py" 2>&1 | grep MD5 | awk '{print $2}')
  echo "zip md5 local $MD5 remote $got"
  if [[ $ok == 0 || "$got" != "$MD5" ]]; then echo "BAD UPLOAD"; $C stop -s $S >/dev/null 2>&1; continue; fi
  $C exec -s $S -f "$W/mk.py" >/dev/null 2>&1
  for f in data/flow/raft/*.json; do [[ -f "$f" ]] && up $S "$f" "/content/data/flow/raft/$(basename "$f")"; done
  $C exec -s $S -f "$W/launch.py"
  while true; do
    sleep 120
    st=$($C exec -s $S -f "$W/state.py" 2>&1 | grep STATE)
    echo "$(date +%H:%M) ${st:-no reply}"
    if [[ -z "$st" ]]; then
      sleep 30; st=$($C exec -s $S -f "$W/state.py" 2>&1 | grep STATE)
      [[ -z "$st" ]] && { echo "SESSION LOST"; $C stop -s $S >/dev/null 2>&1; break; }
    fi
    for f in $($C exec -s $S -f "$W/list.py" 2>&1 | grep FILES | cut -d' ' -f2-); do
      [[ -f "data/flow/raft/$f" ]] || $C download -s $S "/content/data/flow/raft/$f" "data/flow/raft/$f" >/dev/null 2>&1
    done
    $C download -s $S /content/flow.log "$W/flow.log" >/dev/null 2>&1
    if [[ "$st" == *"True"* ]]; then
      [[ "$st" == *"STATE True"* ]] && echo FINISHED || echo "ERROR on the VM, see $W/flow.log"
      $C stop -s $S; exit 0
    fi
  done
done
echo GAVE UP
