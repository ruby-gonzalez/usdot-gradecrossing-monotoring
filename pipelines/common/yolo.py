"""YOLO (Ultralytics, COCO-pretrained, used as-is) over a whole video at a fixed rate.

TensorRT on Jetson:
  Pass a .engine file as `weights` (built by scripts/export_trt.py) and set
  device="cuda".  Ultralytics handles .engine files transparently — same API.
  Use batch=1 for single-frame live inference; batch=16 for fast offline mode.
  The .engine must have been exported with the same imgsz and batch size.
"""

from __future__ import annotations

import cv2

KEEP = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def detect_video(video: str, weights: str = "weights/yolo11n.pt", imgsz: int = 960, rate: float = 5.0,
                 device: str | None = None, conf: float = 0.25, max_seconds: float | None = None,
                 batch: int = 16, half: bool = False) -> dict:
    """Returns {"fps", "size": [w, h], "frames": [{"t", "boxes": [[x1, y1, x2, y2, class, conf], ...]}]}.

    `imgsz` is the size YOLO resizes the frame to (long side) before detection: 960 shrinks a
    1280x720 frame to 75 %, 1280 keeps full resolution (sees smaller objects, slower).
    `half`   request FP16 inference on GPU (ignored for .engine files; baked in at export time).
    """
    from ultralytics import YOLO

    model = YOLO(weights)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    size = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
    every = max(1, int(round(fps / rate)))
    frames, pending, times, k = [], [], [], 0
    kwargs = dict(conf=conf, imgsz=imgsz, classes=list(KEEP), verbose=False)
    if device:
        kwargs["device"] = device
    if half:
        kwargs["half"] = True   # FP16 inference; redundant for .engine (already baked in) but harmless

    def flush():
        for t, res in zip(times, model.predict(pending, **kwargs)):
            frames.append({"t": round(t, 3), "boxes": [
                [round(v, 1) for v in b] + [KEEP[int(c)], round(float(p), 3)]
                for b, c, p in zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist(), res.boxes.conf.tolist())]})
        pending.clear(); times.clear()

    while True:
        if max_seconds is not None and k / fps > max_seconds:
            break
        ok = cap.grab()
        if not ok:
            break
        if k % every == 0:
            ok, f = cap.retrieve()
            if ok:
                pending.append(f); times.append(k / fps)
                if len(pending) == batch:
                    flush()
        k += 1
    if pending:
        flush()
    return {"fps": fps, "size": size, "frames": frames}
