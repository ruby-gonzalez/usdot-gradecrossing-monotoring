# Track 2: segmentation models as occupancy detectors (600 hand-labelled frames)

599 labelled seconds (occupied 417, clear 182). Occupied = at least 50 object pixels inside the area (rail zone + too-close areas) on the 960x540 frame. 'Best threshold' is chosen on these labels (optimistic); 'cross-site' = the pixel threshold that keeps frame recall >= 0.95 on one crossing, applied to the other.

| Method | Frame recall | Frame precision | Clear seconds flagged | Alert time covered | False alert time | Alert episodes | AUC | Cross-site recall / clear flagged (10th->bic; bic->10th) | ms per frame (M4 Pro GPU) |
|---|---|---|---|---|---|---|---|---|---|
| yolo11n-seg | 0.97 | 0.98 | 5% | 96% | 4% | 100% | 0.98 | 0.97 / 12%; 0.72 / 0% | 15 |
| yolo11s-seg | 0.99 | 0.99 | 3% | 99% | 1% | 100% | 0.99 | 0.98 / 4%; 0.49 / 0% | 22 |
| yolo11m-seg | 0.98 | 0.98 | 4% | 99% | 1% | 100% | 0.99 | 0.98 / 6%; 0.47 / 0% | 41 |
| yolo11x-seg | 0.99 | 0.99 | 3% | 99% | 1% | 100% | 0.99 | 0.99 / 4%; 0.49 / 0% | 85 |
| yolo11n+sam2.1 | 0.92 | 0.95 | 10% | 92% | 6% | 100% | 0.95 | 0.89 / 29%; 0.96 / 1% | 309 |
| yolo11n+mobilesam | 0.91 | 0.96 | 9% | 91% | 6% | 100% | 0.95 | 0.87 / 29%; 0.96 / 1% | 100 |
| gdino+sam2.1 | 0.94 | 0.94 | 13% | 95% | 13% | 92% | 0.96 | 0.99 / 46%; 0.44 / 0% | 724 |
| segformer-cityscapes | 0.92 | 0.99 | 3% | 94% | 1% | 100% | 0.96 | 0.89 / 6%; 0.98 / 22% | 40 |
| segformer-ade | 0.99 | 0.98 | 5% | 100% | 4% | 100% | 0.99 | 1.00 / 17%; 0.46 / 0% | 64 |
| m2f-things | 0.99 | 0.97 | 6% | 100% | 4% | 100% | 0.99 | 0.99 / 19%; 0.46 / 0% | 122 |
| m2f-not-ground | 0.99 | 0.97 | 7% | 100% | 5% | 100% | 0.99 | 0.99 / 21%; 0.46 / 0% | 132 |
