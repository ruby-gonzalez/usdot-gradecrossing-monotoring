# E21: VLM with richer inputs (Qwen3-VL-8B, local, zero-shot)

Clips with every new condition: **290** (on_track 102, too_close 67, safe 121). Same 6 frame times as E9/E10, times given in the prompt.

| Condition | Merged F1 | Recall | Precision | FA rate | On-track F1 | On-track recall | 3-class acc. | Macro-F1 | Answers safe / too_close / on_track |
|---|---|---|---|---|---|---|---|---|---|
| E9 A: raw frames | 0.74 | 0.92 | 0.62 | 0.78 | 0.02 | 0.01 | 0.30 | 0.24 | 40 / 249 / 1 |
| E9 B: zone shaded red | 0.75 | 0.99 | 0.60 | 0.93 | 0.00 | 0.00 | 0.26 | 0.17 | 9 / 281 / 0 |
| E10 V: vehicle 1 boxed | 0.75 | 1.00 | 0.60 | 0.95 | 0.00 | 0.00 | 0.25 | 0.16 | 6 / 284 / 0 |
| BX: all vehicles boxed + coordinates | 0.76 | 0.96 | 0.63 | 0.78 | 0.00 | 0.00 | 0.30 | 0.24 | 34 / 256 / 0 |
| CR: close-up crops | 0.74 | 1.00 | 0.59 | 0.96 | 0.00 | 0.00 | 0.25 | 0.15 | 5 / 285 / 0 |
| CRBX: crops + boxes + coordinates | 0.74 | 0.99 | 0.59 | 0.95 | 0.00 | 0.00 | 0.25 | 0.16 | 7 / 283 / 0 |
| FACT: our measurements in the prompt | 0.79 | 0.98 | 0.67 | 0.69 | 0.28 | 0.17 | 0.41 | 0.39 | 41 / 231 / 18 |
| SUBQ: three yes/no questions, fixed rule | 0.03 | 0.02 | 1.00 | 0.00 | 0.00 | 0.00 | 0.42 | 0.22 | 287 / 3 / 0 |
| always ALARM (trivial) | 0.74 | 1.00 | 0.58 | 1.00 | — | — | — | — | — |
| *geometry verdict given to FACT (vehicle 1 only)* | 0.88 | 0.88 | 0.89 | 0.16 | 0.73 | 0.66 | 0.74 | 0.72 | — |

## FACT: does the VLM correct the geometry, or break it?

- The VLM said it agrees with the system on 59% of clips; its label equals the geometry verdict on 50%.
- Alarm decision (merged policy): geometry right on 251, VLM right on 204 of 290.
- Where the geometry was **wrong** (39 clips) the VLM fixed 17; where it was **right** (251) the VLM broke 64.
- 3-class: geometry 0.74, VLM 0.41; fixed 19, broke 114.

## SUBQ: each yes/no question against what it should be

| Question | Says yes | Should be yes (reference) | Agreement with the reference |
|---|---|---|---|
| Does vehicle 1 move? | 95% | 25% (YOLO: not standing still >= 3 s) | 30% |
| Any part over a rail? | 11% | 35% (label on_track) | 67% |
| Past the stop line? | 21% | 58% (label on_track or too_close) | 56% |

Model time per clip: BX 8.4 s, CR 6.4 s, CRBX 8.0 s, FACT 6.6 s, SUBQ 5.9 s

