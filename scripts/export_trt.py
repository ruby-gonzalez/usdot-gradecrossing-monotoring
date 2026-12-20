"""Export a YOLO .pt model to a TensorRT .engine file for the Jetson Orin Nano.

The .engine file is compiled for the specific GPU on this machine — run this script
ON the Jetson, not on a laptop or Colab.  The exported file is saved next to the
source weights with a _trtN suffix (e.g. yolo11m_trt960.engine).

Usage:
    python scripts/export_trt.py --model weights/yolo11m.pt [--imgsz 960] [--fp16] [--batch 1]
    python scripts/export_trt.py --model weights/yolo11n.pt [--imgsz 960] [--fp16] [--batch 1]

Then pass the .engine path as --weights to any pipeline:
    python -m pipelines.yolo_only.run --video V.MP4 --zone Z.json --out-dir runs/yolo \\
        --weights weights/yolo11n_trt960.engine --device cuda
    python -m pipelines.track2.run --video V.MP4 --zones Z.json --out-dir runs/track2 \\
        --weights weights/yolo11m_trt960.engine --device cuda

Notes:
  - Requires: tensorrt, pycuda (installed as part of JetPack / via pip install tensorrt pycuda)
  - FP16 (--fp16) roughly doubles throughput on the Jetson with minimal accuracy loss.
  - The batch size in the .engine must match the batch kwarg passed to detect_video().
    The pipelines use batch=16 by default; use --batch 16 to match, or --batch 1 for
    lowest latency on a single-frame live stream.
  - Build time: ~5-10 minutes per model on the Orin Nano. Output is ~50-150 MB.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Path to the .pt weights file")
    ap.add_argument("--imgsz", type=int, default=960, help="Inference image size (long side), must match pipeline --imgsz")
    ap.add_argument("--fp16", action="store_true", help="Export in FP16 (recommended for Jetson)")
    ap.add_argument("--batch", type=int, default=1, help="Max batch size (1 = live stream, 16 = offline / batch mode)")
    ap.add_argument("--out", default=None, help="Output path for the .engine file (default: next to the .pt with a suffix)")
    a = ap.parse_args()

    src = Path(a.model)
    if not src.exists():
        # Try auto-downloading via ultralytics
        print(f"[export_trt] {src} not found locally — ultralytics will download it.", flush=True)

    suffix = f"_trt{a.imgsz}{'_fp16' if a.fp16 else ''}_b{a.batch}"
    out_path = Path(a.out) if a.out else src.with_name(src.stem + suffix + ".engine")

    try:
        from ultralytics import YOLO
    except ImportError:
        print("ERROR: ultralytics is not installed.  Run:  pip install ultralytics", file=sys.stderr)
        return 1

    print(f"[export_trt] Loading {src} ...", flush=True)
    model = YOLO(str(src))

    print(f"[export_trt] Exporting to TensorRT  imgsz={a.imgsz}  fp16={a.fp16}  batch={a.batch}", flush=True)
    print("[export_trt] This takes ~5-10 minutes on the Orin Nano — please wait ...", flush=True)

    exported = model.export(
        format="engine",
        imgsz=a.imgsz,
        half=a.fp16,
        batch=a.batch,
        device=0,           # CUDA device 0
        verbose=True,
    )

    # Ultralytics saves the .engine next to the .pt by default; rename/move if needed.
    default_out = src.with_suffix(".engine")
    if default_out.exists() and default_out != out_path:
        default_out.rename(out_path)
        print(f"[export_trt] Moved  {default_out} -> {out_path}", flush=True)
    elif Path(str(exported)).exists() and Path(str(exported)) != out_path:
        Path(str(exported)).rename(out_path)
        print(f"[export_trt] Moved  {exported} -> {out_path}", flush=True)
    else:
        print(f"[export_trt] Saved  {out_path}", flush=True)

    print(f"\n[export_trt] Done.  Use --weights {out_path} in any pipeline.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
