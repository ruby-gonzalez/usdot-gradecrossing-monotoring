"""Find which unclipped recording (and when) each short clip was cut from."""
import cv2, glob, json, numpy as np
R = "data/railwayvids"

def sig(f):
    g = cv2.cvtColor(cv2.resize(f, (64, 36), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    g[:4] = 0                                    # timestamp overlay
    return ((g - g.mean()) / (g.std() + 1e-6)).ravel()

def scan(p, step_s=0.5):
    c = cv2.VideoCapture(p); fps = c.get(5); every = max(1, int(round(step_s * fps))); i = 0; ts, ss = [], []
    while True:
        ok = c.grab()
        if not ok: break
        if i % every == 0:
            ok, f = c.retrieve()
            if ok: ts.append(i / fps); ss.append(sig(f))
        i += 1
    return np.array(ts), np.stack(ss)

long = {p: scan(p) for p in sorted(glob.glob(f"{R}/*/unclipped/*.MP4"))}
out = []
for clip in sorted(glob.glob(f"{R}/*/*/clip*.mp4")):
    c = cv2.VideoCapture(clip); fps = c.get(5); n = int(c.get(7))
    c.set(1, n // 2); ok, f = c.read(); s = sig(f)
    best = (-1, None, None)
    for p, (ts, ss) in long.items():
        corr = ss @ s / len(s); k = int(corr.argmax())
        if corr[k] > best[0]: best = (float(corr[k]), p, float(ts[k]))
    start = best[2] - (n // 2) / fps
    out.append({"clip": clip.replace(R + "/", ""), "source": best[1].replace(R + "/", ""), "start_in_source": round(start, 1),
                "corr": round(best[0], 3), "duration": round(n / fps, 1)})
    print(f"{out[-1]['clip']:32s} <- {out[-1]['source']:34s} @ {start:7.1f}s  corr {best[0]:.2f}", flush=True)
json.dump(out, open("experiments/railwayvids/clip_sources.json", "w"), indent=1)
