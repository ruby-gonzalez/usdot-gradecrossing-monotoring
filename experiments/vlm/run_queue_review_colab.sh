#!/bin/bash
# E33b driver: queue review with Qwen3-VL on a Colab L4. Uploads the items and images (16 MB parts), runs
# queue_review_colab.py detached, downloads the result files every 2 minutes, and on a lost VM starts a new one that
# continues (the downloaded results are uploaded back, finished items are skipped). Uploads are retried (8 MB parts)
# and the joined zip is checked against the local md5 before the job starts. Run from occupancy-monitor/.
set -u
C=.venv-colab/colab; GPU=${GPU:-L4}; R=data/vlm_runs/queue_review; OUTD=$R/colab; P=$OUTD/parts8; mkdir -p "$P"
if [[ ! -f "$OUTD/qr.zip" ]]; then
  (cd "$R" && zip -q -r colab/qr.zip items.json frames collage_c3 collage_c8)
fi
[[ -f "$P/qr.part.aa" ]] || split -b 8m "$OUTD/qr.zip" "$P/qr.part."
MD5=$(md5 -q "$OUTD/qr.zip")
up() { for k in 1 2 3 4 5; do $C upload -s "$1" "$2" "$3" 2>&1 | grep -q "Uploaded" && return 0; sleep 5; done; echo "UPLOAD FAILED $2"; return 1; }
printf 'import subprocess, hashlib\nsubprocess.run("cd /content && cat qr.part.* > qr.zip", shell=True)\nprint("MD5", hashlib.md5(open("/content/qr.zip","rb").read()).hexdigest())\n' > "$OUTD/join.py"
printf 'import subprocess\nsubprocess.Popen("mkdir -p /content/qr && cd /content/qr && unzip -q -o ../qr.zip && cd /content && nohup python /content/queue_review_colab.py > /content/qr.log 2>&1 &", shell=True)\n' > "$OUTD/launch.py"
printf 'import os, glob\nt = open("/content/qr.log").read() if os.path.exists("/content/qr.log") else ""\nn = sum(len(open(f).read().splitlines()) for f in glob.glob("/content/qr_out/*.jsonl"))\nprint("STATE", "ALL DONE" in t, n, "Traceback" in t)\n' > "$OUTD/state.py"
for attempt in 1 2 3 4; do
  S=qr_$attempt; echo "attempt $attempt on $GPU"
  $C new -s $S --gpu $GPU || { sleep 60; continue; }
  ok=1
  for f in "$P"/qr.part.*; do up $S "$f" "/content/$(basename "$f")" || ok=0; done
  up $S experiments/vlm/queue_review.py /content/queue_review.py || ok=0
  up $S experiments/vlm/queue_review_colab.py /content/queue_review_colab.py || ok=0
  got=$($C exec -s $S -f "$OUTD/join.py" 2>&1 | grep MD5 | awk '{print $2}')
  echo "zip md5 local $MD5 remote $got"
  if [[ $ok == 0 || "$got" != "$MD5" ]]; then echo "BAD UPLOAD"; $C stop -s $S >/dev/null 2>&1; continue; fi
  printf 'import os\nos.makedirs("/content/qr_out", exist_ok=True)\n' > "$OUTD/mk.py"; $C exec -s $S -f "$OUTD/mk.py"
  for f in "$OUTD"/*.jsonl; do [[ -f "$f" ]] && up $S "$f" "/content/qr_out/$(basename "$f")"; done
  $C exec -s $S -f "$OUTD/launch.py"
  while true; do
    sleep 120
    st=$($C exec -s $S -f "$OUTD/state.py" 2>&1 | grep STATE)
    echo "$(date +%H:%M) ${st:-no reply}"
    if [[ -z "$st" ]]; then
      sleep 30; st=$($C exec -s $S -f "$OUTD/state.py" 2>&1 | grep STATE)
      [[ -z "$st" ]] && { echo "SESSION LOST"; $C stop -s $S >/dev/null 2>&1; break; }
    fi
    for v in sep c3 c8; do $C download -s $S "/content/qr_out/Qwen3-VL-8B_$v.jsonl" "$OUTD/Qwen3-VL-8B_$v.jsonl" >/dev/null 2>&1; done
    $C download -s $S /content/qr.log "$OUTD/qr.log" >/dev/null 2>&1
    if [[ "$st" == *"True"* ]]; then
      [[ "$st" == *"STATE True"* ]] && echo FINISHED || echo "ERROR on the VM, see $OUTD/qr.log"
      $C stop -s $S; exit 0
    fi
  done
done
echo GAVE UP
