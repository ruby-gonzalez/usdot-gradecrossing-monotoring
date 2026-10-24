# Which model for the CHECK queue (full confidence-level pipeline, Track 1, merged policy, v4 labels)

274 alarm-worthy clips; 3.77 h. HIGH / NORMAL unchanged: HIGH 51.2/h, 192/193 correct; NORMAL 4.2/h, 9/16 correct; YOLO recall 0.90 (246/274). Only the CHECK model changes.

Precision = CHECK items on alarm-worthy clips / items on any labelled clip. Events per 10 items = real events added beyond YOLO per 10 CHECK items (the reviewer's yield).

| CHECK model | Threshold | CHECK items / h | Precision | At unlabelled moments | Events added beyond YOLO | Events per 10 items | Cumulative recall |
|---|---|---|---|---|---|---|---|
| LR (published, v3 labels) | 0.5 | 14.6 | 0.20 (11/55) | 0% | +14 | 2.5 | 0.95 (260/274) |
| LR v4 | 0.5 | 15.9 | 0.17 (10/58) | 3% | +12 | 2.0 | 0.94 (258/274) |
| kNN k=10 | 0.4 | 21.5 | 0.25 (15/59) | 27% | +12 | 1.5 | 0.94 (258/274) |
| kNN k=10 | 0.5 | 16.4 | 0.28 (13/47) | 24% | +11 | 1.8 | 0.94 (257/274) |
| kNN k=10 | 0.6 | 10.1 | 0.44 (11/25) | 34% | +10 | 2.6 | 0.93 (256/274) |
| kNN k=25 | 0.4 | 17.8 | 0.24 (11/46) | 31% | +12 | 1.8 | 0.94 (258/274) |
| kNN k=25 | 0.5 | 11.9 | 0.36 (13/36) | 20% | +13 | 2.9 | 0.95 (259/274) |
| kNN k=25 | 0.6 | 9.0 | 0.48 (14/29) | 15% | +13 | 3.8 | 0.95 (259/274) |
| kNN k=50 | 0.4 | 16.2 | 0.24 (11/45) | 26% | +13 | 2.1 | 0.95 (259/274) |
| kNN k=50 | 0.5 | 12.7 | 0.35 (14/40) | 17% | +14 | 2.9 | 0.95 (260/274) |
| kNN k=50 | 0.6 | 6.9 | 0.57 (12/21) | 19% | +14 | 5.4 | 0.95 (260/274) |
| kNN k=25, other crossing only | 0.4 | 16.2 | 0.05 (2/39) | 36% | +1 | 0.2 | 0.90 (247/274) |
| kNN k=25, other crossing only | 0.5 | 14.1 | 0.10 (4/40) | 25% | +3 | 0.6 | 0.91 (249/274) |
| kNN k=25, other crossing only | 0.6 | 9.3 | 0.11 (3/27) | 23% | +1 | 0.3 | 0.90 (247/274) |
| kNN k=25, same camera setup only | 0.4 | 17.5 | 0.18 (8/45) | 32% | +9 | 1.4 | 0.93 (255/274) |
| kNN k=25, same camera setup only | 0.5 | 12.2 | 0.31 (12/39) | 15% | +12 | 2.6 | 0.94 (258/274) |
| kNN k=25, same camera setup only | 0.6 | 9.0 | 0.46 (12/26) | 24% | +11 | 3.2 | 0.94 (257/274) |

## Which real events the queues add (of the 28 alarm-worthy clips YOLO + geometry misses)

- LR (published) adds 14, LR v4 12, kNN k=25 13.
- Both LR (published) and kNN: 13; only LR: 1; only kNN: 0; either: 14 (cumulative recall 0.95).
- Still missed by YOLO and both queues: 14.

| Clip | Class | Start–end (s) | LR (published) | kNN k=25 |
|---|---|---|---|---|
| 10th_DSCF0270 | close | 87–107 | yes | yes |
| 10th_DSCF0302 | close | 112–137 | yes |  |
| 10th_DSCF0315 | close | 483–497 |  |  |
| 10th_DSCF0348 | close | 59–64 |  |  |
| 10th_DSCF0348 | close | 151–161 |  |  |
| 10th_DSCF0348 | on | 270–277 | yes | yes |
| 10th_DSCF0348 | close | 277–283 | yes | yes |
| 10th_DSCF0348 | close | 424–429 | yes | yes |
| 10th_DSCF0348 | on | 469–474 |  |  |
| 10th_DSCF0390 | close | 227–231 | yes | yes |
| bicentennial_DSCF0017 | close | 514–519 |  |  |
| bicentennial_DSCF0053 | on | 177–181 |  |  |
| bicentennial_DSCF0064 | close | 351–355 |  |  |
| bicentennial_DSCF0064 | close | 358–368 |  |  |
| bicentennial_DSCF0064 | close | 368–379 |  |  |
| bicentennial_DSCF0066 | close | 341–346 | yes | yes |
| bicentennial_DSCF0066 | close | 350–355 | yes | yes |
| bicentennial_DSCF0066 | on | 377–382 | yes | yes |
| bicentennial_DSCF0066 | close | 444–448 | yes | yes |
| bicentennial_DSCF0066 | close | 475–487 | yes | yes |
| bicentennial_DSCF0066 | close | 487–513 | yes | yes |
| bicentennial_DSCF0383 | close | 243–249 |  |  |
| bicentennial_DSCF0383 | on | 442–447 |  |  |
| bicentennial_DSCF0384 | on | 564–572 |  |  |
| bicentennial_DSCF0385 | close | 88–93 |  |  |
| bicentennial_DSCF0385 | close | 403–407 | yes | yes |
| bicentennial_DSCF0385 | close | 410–415 | yes | yes |
| bicentennial_DSCF0385 | close | 453–457 |  |  |

Union of the two queues: 19.1 items/h, precision 0.20 (13/64), +14 events.

## What it shows

- **The kNN queue adds no new events; it reaches the same ones with fewer items.** kNN k=25 adds 13 events, all of them
  also added by the published logistic-regression queue (which adds 14). The gain is in reviewer yield: 2.9 real events per
  10 items against 2.5, at 11.9 items/h against 14.6.
- **Best setting: kNN k=50, threshold 0.6:** the same +14 events and 0.95 recall as the published queue, at 6.9 items/h
  instead of 14.6, i.e. 5.4 real events per 10 items instead of 2.5. k and the threshold were chosen on these same
  recordings, so this needs confirming on new footage.
- **Caveat on precision:** 15–34% of kNN items fall at unlabelled moments; logistic regression's items fall almost
  entirely on labelled clips. Its higher precision on labelled clips (0.36–0.57 vs 0.20) partly comes from this, so the
  "events per 10 items" column, which counts every item, is the fair comparison. Counting every unlabelled item as
  wrong, kNN k=50 / 0.6 is still 12 / 26 = 46% real against 11 / 55 = 20%.
- **The memory must come from the same camera setup.** Memory from other recordings of the same setup: +12 events (close
  to the full memory). Memory from the other crossing only: +1 to +3 events, and 5–11% precision. At a new site the queue
  needs labelled seconds from that site first.
- **The union of the two queues** adds nothing (+14, the LR set) and costs more items (19.1/h).
- 14 of the 28 alarm-worthy clips YOLO misses are missed by every queue as well.
