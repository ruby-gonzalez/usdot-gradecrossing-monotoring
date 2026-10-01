"""Temporal-median background per recording (60 frames spread over the whole video),
plus a view-similarity matrix to group recordings that share a camera framing."""
import cv2, glob, json, numpy as np
from pathlib import Path
OUT = Path("data/railwayvids_work/refs")
meds = {}
for p in sorted(glob.glob("data/railwayvids/*/unclipped/*.MP4")):
    rec = p.split("railwayvids/")[1].replace("/unclipped/", "_")[:-4]
    c = cv2.VideoCapture(p); n = int(c.get(7)); fr = []
    for i in np.linspace(0, n - 2, 60).astype(int):
        c.set(1, int(i)); ok, f = c.read()
        if ok: fr.append(f)
    med = np.median(np.stack(fr), axis=0).astype(np.uint8)
    cv2.imwrite(str(OUT / f"{rec}.png"), med); meds[rec] = med
    print(rec, len(fr), flush=True)
# structure similarity: NCC of gradient magnitude at low res (lighting-robust-ish)
def g(img):
    x = cv2.cvtColor(cv2.resize(img, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    x[:6] = 0
    m = cv2.magnitude(cv2.Sobel(x, cv2.CV_32F, 1, 0), cv2.Sobel(x, cv2.CV_32F, 0, 1))
    return ((m - m.mean()) / (m.std() + 1e-6)).ravel()
names = list(meds); G = np.stack([g(meds[k]) for k in names]); S = G @ G.T / G.shape[1]
json.dump({"names": names, "sim": S.round(3).tolist()}, open(OUT / "view_similarity.json", "w"))
for i, a in enumerate(names):
    near = [f"{names[j].split('_')[1]}:{S[i, j]:.2f}" for j in np.argsort(-S[i]) if j != i][:4]
    print(f"{a:24s} most similar: {' '.join(near)}")
