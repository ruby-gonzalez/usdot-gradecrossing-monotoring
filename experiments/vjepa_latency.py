"""Latency of the V-JEPA 2 ViT-L encoder on this machine (encoder only, no predictor)."""
import time, torch
from transformers import AutoModel
dev = "mps" if torch.backends.mps.is_available() else "cpu"
model = AutoModel.from_pretrained("facebook/vjepa2-vitl-fpc64-256", attn_implementation="sdpa").eval()
print("params (M):", round(sum(p.numel() for p in model.encoder.parameters()) / 1e6))
for device, dtype in [(dev, torch.float16), (dev, torch.float32), ("cpu", torch.float32)]:
    m = model.to(device=device, dtype=dtype)
    for frames in (16, 64):
        x = torch.randn(1, frames, 3, 256, 256, device=device, dtype=dtype)
        with torch.no_grad():
            m(pixel_values_videos=x, skip_predictor=True)   # warm-up
            if device == "mps": torch.mps.synchronize()
            n = 3 if device == "cpu" else 5
            t0 = time.perf_counter()
            for _ in range(n):
                out = m(pixel_values_videos=x, skip_predictor=True)
            if device == "mps": torch.mps.synchronize()
        dt = (time.perf_counter() - t0) / n
        print(f"{device:4s} {str(dtype).split('.')[-1]:8s} {frames:2d} frames: {dt*1000:7.0f} ms/clip  "
              f"tokens={out.last_hidden_state.shape[1]}  -> {frames/dt:5.1f} video-frames/s")
