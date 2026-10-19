# Tier 2 #8: pasted debris on the rails

Detected = flagged for >= 3 consecutive seconds of the 8 s the object is there. False = the same on the same stretch without an object.

| Detector | All objects | cardboard box | cone | tyre | rubbish bag | day | night | near | middle | far | False (no object) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| YOLO, vehicle classes (Track 2 rule) | 17% (12/72) | 17% (3/18) | 17% (3/18) | 17% (3/18) | 17% (3/18) | 50% (12/24) | 0% (0/48) | 17% (4/24) | 17% (4/24) | 17% (4/24) | 17% (1/6) |
| YOLO, any COCO class | 15% (11/72) | 44% (8/18) | 0% (0/18) | 0% (0/18) | 17% (3/18) | 17% (4/24) | 15% (7/48) | 21% (5/24) | 12% (3/24) | 12% (3/24) | 0% (0/6) |
| YOLO11s-seg | 3% (2/72) | 6% (1/18) | 0% (0/18) | 6% (1/18) | 0% (0/18) | 4% (1/24) | 2% (1/48) | 0% (0/24) | 8% (2/24) | 0% (0/24) | 0% (0/6) |
| SegFormer ADE20k | 3% (2/72) | 0% (0/18) | 0% (0/18) | 6% (1/18) | 6% (1/18) | 4% (1/24) | 2% (1/48) | 0% (0/24) | 4% (1/24) | 4% (1/24) | 0% (0/6) |
| Mask2Former not-ground | 4% (3/72) | 0% (0/18) | 0% (0/18) | 0% (0/18) | 17% (3/18) | 4% (1/24) | 4% (2/48) | 4% (1/24) | 4% (1/24) | 4% (1/24) | 0% (0/6) |
| V-JEPA 2 vs clear normal | 92% (66/72) | 89% (16/18) | 100% (18/18) | 89% (16/18) | 89% (16/18) | 75% (18/24) | 100% (48/48) | 100% (24/24) | 100% (24/24) | 75% (18/24) | 0% (0/6) |
| ResNet-18 vs clear normal | 90% (65/72) | 94% (17/18) | 89% (16/18) | 89% (16/18) | 89% (16/18) | 79% (19/24) | 96% (46/48) | 100% (24/24) | 100% (24/24) | 71% (17/24) | 0% (0/6) |

Object size in pixels (largest side): near 124, middle 95, far 70.
Examples: `data/tier2/debris/examples/`.
