"""E41 driver: run the best pipeline on all 23 recordings on a Colab GPU and bring the results back.

  1  session (A100 by default), ultralytics installed
  2  code + zones + YOLO11m weights (one small zip); the original videos in 8 MB parts, several uploads at a time,
     joined on the VM and checked against their md5
  3  python -m pipelines.best.run analyse for every recording, detached; each finished run is downloaded at once
  4  locally: leave-one-recording-out memories + score (evaluate.py --memories, run.py score)
  5  the CHECK queues go back up; run.py describe without and with --flow (Qwen3-VL-8B, RAFT); downloaded
  6  session stopped. Then: .venv-vjepa/bin/python experiments/best_pipeline/evaluate.py --evaluate

    .venv-vjepa/bin/python experiments/best_pipeline/colab_eval.py [--gpu A100]
Steps already done are skipped when run again (runs present locally / on the VM).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
C = str(ROOT / ".venv-colab" / "colab")
B = ROOT / "data" / "best_pipeline"; RUNS = B / "runs"; UP = B / "upload"
GPU = sys.argv[sys.argv.index("--gpu") + 1] if "--gpu" in sys.argv else "A100"
S = "best_" + GPU.lower()
FILES = ["detections.json", "track1.json", "track2.json", "features.npz", "empty.jpg", "timing.json"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def colab(*args, timeout=900, check=False):
    r = subprocess.run([C, *args], capture_output=True, text=True, timeout=timeout)
    if check and r.returncode:
        raise RuntimeError(f"colab {' '.join(args[:3])}: {r.stdout[-400:]} {r.stderr[-400:]}")
    return r.stdout + r.stderr


def up(src, dst, tries=6):
    for k in range(tries):
        try:
            if "Uploaded" in colab("upload", "-s", S, str(src), dst, timeout=600):
                return True
        except subprocess.TimeoutExpired:
            pass
        time.sleep(3 + 2 * k)
    log("UPLOAD FAILED", src); return False


def down(src, dst):
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    for k in range(4):
        try:
            if "Downloaded" in colab("download", "-s", S, src, str(dst), timeout=600):
                return True
        except subprocess.TimeoutExpired:
            pass
        time.sleep(3)
    return False


def remote(code, timeout=600):
    p = B / "_remote.py"; p.write_text(code)
    for k in range(3):
        try:
            return colab("exec", "-s", S, "-f", str(p), timeout=timeout)
        except subprocess.TimeoutExpired:
            time.sleep(5)
    return ""


def recordings():
    return sorted(p.stem for p in (ROOT / "data" / "railwayvids_work" / "yolo_full").glob("*.json"))


def video(rec):
    site, name = rec.split("_", 1)
    return ROOT / "data" / "railwayvids" / site / "unclipped" / f"{name}.MP4"


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def flow_only() -> int:
    """re-run only `describe --flow` for the recordings that have CHECK items (new session; run files uploaded back)"""
    recs = [r for r in recordings() if json.loads((RUNS / r / "check_queue.json").read_text())]
    log("flow pass for", len(recs), "recordings:", " ".join(recs))
    if S not in colab("sessions"):
        log(colab("new", "-s", S, "--gpu", GPU, timeout=1200, check=True)[-120:])
    code = UP / "code_flow.zip"
    with zipfile.ZipFile(code, "w") as z:
        for p in (ROOT / "pipelines").rglob("*.py"):
            z.write(p, p.relative_to(ROOT))
        for r in recs:
            z.write(ROOT / "data" / "zones_v2" / f"{r}.json", f"zones/{r}.json")
            for f in ("detections.json", "check_queue.json", "empty.jpg"):
                z.write(RUNS / r / f, f"runs/{r}/{f}")
    up(code, "/content/code_flow.zip")
    remote('import subprocess\nsubprocess.run("mkdir -p /content/repo /content/videos && cd /content/repo && unzip -q -o ../code_flow.zip && cp -r runs /content/", shell=True)\nprint("ok")')
    for r in recs:
        d = UP / r; parts = sorted(d.glob("part.*")) or None
        if parts is None:
            d.mkdir(exist_ok=True); subprocess.run(["split", "-b", "8m", str(video(r)), str(d / "part.")], check=True); parts = sorted(d.glob("part.*"))
        remote(f'import os\nos.makedirs("/content/up/{r}", exist_ok=True)\nprint("ok")')
        with ThreadPoolExecutor(6) as ex:
            res_up = list(ex.map(lambda p: up(p, f"/content/up/{r}/{p.name}"), parts))
        for rnd in range(3):
            if all(res_up):
                break
            time.sleep(30); res_up = [k or up(p, f"/content/up/{r}/{p.name}") for p, k in zip(parts, res_up)]
        want = md5(video(r))
        for k in range(3):
            res = remote(f'import subprocess, hashlib\nsubprocess.run("cat /content/up/{r}/part.* > /content/videos/{r}.MP4", shell=True)\n'
                         f'h = hashlib.md5()\nf = open("/content/videos/{r}.MP4", "rb")\nfor c in iter(lambda: f.read(1 << 22), b""): h.update(c)\nprint("MD5", h.hexdigest())')
            if f"MD5 {want}" in res:
                break
            time.sleep(10)
        else:
            log(r, "MD5 MISMATCH"); return 1
        log(r, "video ok")
    (B / "jobs_flow.json").write_text(json.dumps([[f"/content/videos/{r}.MP4", f"zones/{r}.json", f"/content/runs/{r}"] for r in recs]))
    up(B / "jobs_flow.json", "/content/jobs_flow.json")
    (B / "worker_flow.sh").write_text("cd /content/repo\npython -m pipelines.best.run describe --jobs /content/jobs_flow.json --device cuda --flow\necho ALL DONE\n")
    up(B / "worker_flow.sh", "/content/worker_flow.sh")
    remote('import subprocess\nsubprocess.Popen("nohup bash /content/worker_flow.sh > /content/describe_flow.log 2>&1 &", shell=True)\nprint("launched")')
    while True:
        time.sleep(60)
        st = remote('import os\nt = open("/content/describe_flow.log").read() if os.path.exists("/content/describe_flow.log") else ""\nprint("STATE", "ALL DONE" in t, "Traceback" in t, t.count("described"))')
        log(st.strip()[-40:])
        if "STATE True" in st or "STATE False True" in st:
            break
    down("/content/describe_flow.log", B / "describe_flow.log")
    for r in recs:
        down(f"/content/runs/{r}/check_queue.json", RUNS / r / "check_queue.json")
    log(colab("stop", "-s", S)[-80:])
    return 0


def main() -> int:
    if "--flow-only" in sys.argv:
        return flow_only()
    recs = recordings(); RUNS.mkdir(parents=True, exist_ok=True); UP.mkdir(parents=True, exist_ok=True)
    todo = [r for r in recs if not all((RUNS / r / f).exists() for f in ("detections.json", "features.npz", "timing.json"))]
    if "best_" not in colab("sessions"):
        log("new session", S); log(colab("new", "-s", S, "--gpu", GPU, timeout=1200, check=True)[-200:])
        log(colab("install", "-s", S, "ultralytics", timeout=1200)[-120:])
    # code bundle
    code = UP / "code.zip"
    with zipfile.ZipFile(code, "w") as z:
        for p in (ROOT / "pipelines").rglob("*.py"):
            z.write(p, p.relative_to(ROOT))
        for r in recs:
            z.write(ROOT / "data" / "zones_v2" / f"{r}.json", f"zones/{r}.json")
        z.write(ROOT / "weights" / "yolo11m.pt", "weights/yolo11m.pt")
    up(code, "/content/code.zip")
    remote('import subprocess\nsubprocess.run("mkdir -p /content/repo /content/videos /content/runs && cd /content/repo && unzip -q -o ../code.zip", shell=True)\nprint("ok")')
    # videos
    have = remote('import os\nprint("HAVE", " ".join(f[:-4] for f in os.listdir("/content/videos") if f.endswith(".MP4")))')
    have = set(have.split("HAVE", 1)[1].split()) if "HAVE" in have else set()
    need = [r for r in todo if r not in have]
    log(f"{len(todo)} recordings to analyse, {len(need)} videos to upload")
    sums = {}
    for r in need:
        d = UP / r; d.mkdir(exist_ok=True)
        if not list(d.glob("part.*")):
            subprocess.run(["split", "-b", "8m", str(video(r)), str(d / "part.")], check=True)
        sums[r] = md5(video(r))
        parts = sorted(d.glob("part.*"))
        tic = time.time()
        remote(f'import os\nos.makedirs("/content/up/{r}", exist_ok=True)\nprint("ok")')
        with ThreadPoolExecutor(6) as ex:
            res_up = list(ex.map(lambda p: up(p, f"/content/up/{r}/{p.name}"), parts))
        for rnd in range(3):                   # network bursts: give the failed parts more rounds, slower
            failed = [p for p, k in zip(parts, res_up) if not k]
            if not failed:
                break
            log(r, f"retrying {len(failed)} parts (round {rnd + 1})"); time.sleep(30)
            res_up = [k or up(p, f"/content/up/{r}/{p.name}") for p, k in zip(parts, res_up)]
        ok = all(res_up)
        good = False
        for k in range(3):                     # the exec connection sometimes drops: retry the join + check
            res = remote(f'import subprocess, hashlib\nsubprocess.run("cat /content/up/{r}/part.* > /content/videos/{r}.tmp && mv /content/videos/{r}.tmp /content/videos/{r}.MP4", shell=True)\n'
                         f'h = hashlib.md5()\nf = open("/content/videos/{r}.MP4", "rb")\nfor c in iter(lambda: f.read(1 << 22), b""): h.update(c)\nprint("MD5", h.hexdigest())')
            good = ok and f"MD5 {sums[r]}" in res
            if good:
                remote(f'import shutil\nshutil.rmtree("/content/up/{r}", ignore_errors=True)\nprint("ok")')
                break
            time.sleep(10)
        log(r, f"{len(parts)} parts in {time.time() - tic:.0f} s", "md5 ok" if good else f"MD5 MISMATCH {res[-120:]}")
        if not good:
            return 1
    # analyse, detached
    if todo:
        worker = "cd /content/repo\n" + "".join(
            f'[ -f /content/runs/{r}/timing.json ] || python -m pipelines.best.run analyse --video /content/videos/{r}.MP4 '
            f'--zones zones/{r}.json --out-dir /content/runs/{r} --device cuda --weights weights/yolo11m.pt\n' for r in todo) + "echo ALL DONE\n"
        (B / "worker.sh").write_text(worker); up(B / "worker.sh", "/content/worker.sh")
        remote('import subprocess\nsubprocess.Popen("nohup bash /content/worker.sh > /content/analyse.log 2>&1 &", shell=True)\nprint("launched")')
        while True:
            time.sleep(90)
            st = remote('import os, glob\nt = open("/content/analyse.log").read() if os.path.exists("/content/analyse.log") else ""\n'
                        'print("DONE", " ".join(os.path.basename(os.path.dirname(p)) for p in glob.glob("/content/runs/*/timing.json")))\n'
                        'print("STATE", "ALL DONE" in t, "Traceback" in t)')
            if "STATE" not in st:
                log("no reply"); continue
            done = st.split("DONE", 1)[1].split("STATE")[0].split()
            for r in done:
                if not (RUNS / r / "timing.json").exists():
                    for f in FILES:
                        down(f"/content/runs/{r}/{f}", RUNS / r / f)
                    log("downloaded", r, (RUNS / r / "timing.json").read_text() if (RUNS / r / "timing.json").exists() else "")
            if "Traceback" in st.split("STATE", 1)[1] or "True False" in st.split("STATE", 1)[1]:
                down("/content/analyse.log", B / "analyse.log")
                if "Traceback" in st.split("STATE", 1)[1]:
                    log("ERROR on the VM, see", B / "analyse.log"); return 1
                break
    # memories + score (local)
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    subprocess.run([sys.executable, str(HERE / "evaluate.py"), "--memories"], check=True, cwd=ROOT, env=env)
    for r in recs:
        subprocess.run([sys.executable, "-m", "pipelines.best.run", "score", "--out-dir", str(RUNS / r), "--memory", str(B / "memory" / f"{r}.npz")],
                       check=True, cwd=ROOT, env=env)
    # describe on the VM (VLM, then VLM + flow)
    for r in recs:
        up(RUNS / r / "check_queue.json", f"/content/runs/{r}/check_queue.json")
    (B / "jobs.json").write_text(json.dumps([[f"/content/videos/{r}.MP4", f"zones/{r}.json", f"/content/runs/{r}"] for r in recs]))
    up(B / "jobs.json", "/content/jobs.json")
    worker = ("cd /content/repo\npython -m pipelines.best.run describe --jobs /content/jobs.json --device cuda\n"
              "python -m pipelines.best.run describe --jobs /content/jobs.json --device cuda --flow\necho ALL DONE\n")
    (B / "worker_describe.sh").write_text(worker); up(B / "worker_describe.sh", "/content/worker_describe.sh")
    remote('import subprocess\nsubprocess.Popen("nohup bash /content/worker_describe.sh > /content/describe.log 2>&1 &", shell=True)\nprint("launched")')
    while True:
        time.sleep(90)
        st = remote('import os\nt = open("/content/describe.log").read() if os.path.exists("/content/describe.log") else ""\nprint("STATE", "ALL DONE" in t, "Traceback" in t, t.count("described"))')
        log(st.strip()[-60:])
        if "STATE True" in st or "STATE False True" in st:
            break
    down("/content/describe.log", B / "describe.log")
    for r in recs:
        down(f"/content/runs/{r}/check_queue.json", RUNS / r / "check_queue.json")
    log(colab("stop", "-s", S)[-80:])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
