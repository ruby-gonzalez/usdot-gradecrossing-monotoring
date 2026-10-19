# Tier 2 #11b: Track 2 on the fresh hand-labelled test set

345 random seconds (15 per recording, none labelled before): 248 occupied, 97 clear; day 210, dusk 45, night 90.

| Method | Occupied found | Clear wrongly occupied | Accuracy | Night: found / wrongly occupied |
|---|---|---|---|---|
| **automatic truth (truth_v1)** | 1.00 | 2% | 99% | 1.00 / 2% |
| yolo11n box bottoms | 0.96 | 4% | 96% | 0.83 / 0% |
| yolo11n box any part | 0.96 | 7% | 95% | 0.85 / 0% |
| yolo11m box bottoms | 1.00 | 5% | 99% | 1.00 / 2% |
| yolo11m box any part | 1.00 | 7% | 98% | 1.00 / 2% |
| yolo11n-seg | 0.97 | 3% | 97% | 0.87 / 5% |
| yolo11s-seg | 0.99 | 2% | 99% | 0.98 / 2% |
| yolo11m-seg | 1.00 | 2% | 99% | 1.00 / 0% |
| yolo11x-seg | 1.00 | 2% | 99% | 1.00 / 2% |
| yolo11n+sam2.1 | 0.98 | 4% | 97% | 0.94 / 2% |
| yolo11n+mobilesam | 0.97 | 4% | 97% | 0.89 / 2% |
| gdino+sam2.1 | 0.98 | 1% | 99% | 1.00 / 0% |
| segformer-cityscapes | 0.98 | 5% | 97% | 0.94 / 2% |
| segformer-ade | 1.00 | 2% | 99% | 1.00 / 2% |
| m2f-things | 0.99 | 0% | 99% | 0.98 / 0% |
| m2f-not-ground | 0.99 | 0% | 99% | 0.98 / 0% |

Change scores (one value per second; AUC occupied vs clear, 1 = perfect):

| Score | V-JEPA 2 | ResNet-18 |
|---|---|---|
| 40 moments, same video | 0.88 | 0.91 |
| clear normal | 0.92 | 0.88 |
| clear + traffic bank | 0.87 | 0.81 |
| classifier | 0.91 | 0.90 |
