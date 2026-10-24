# Which model for the CHECK queue (full confidence-level pipeline, Track 1, merged policy, v4 labels)

274 alarm-worthy clips; 3.77 h. HIGH / NORMAL unchanged: HIGH 52.0/h, 186/193 correct; NORMAL 3.7/h, 9/14 correct; YOLO recall 0.91 (248/274). Only the CHECK model changes.

Precision = CHECK items on alarm-worthy clips / items on any labelled clip. Events per 10 items = real events added beyond YOLO per 10 CHECK items (the reviewer's yield).

| CHECK model | Threshold | CHECK items / h | Precision | At unlabelled moments | Events added beyond YOLO | Events per 10 items | Cumulative recall |
|---|---|---|---|---|---|---|---|
| LR (published, v3 labels) | 0.5 | 11.7 | 0.16 (7/44) | 0% | +8 | 1.8 | 0.93 (256/274) |
| LR v4 | 0.5 | 13.8 | 0.20 (10/51) | 2% | +9 | 1.7 | 0.94 (257/274) |
| kNN k=10 | 0.4 | 18.0 | 0.28 (13/47) | 31% | +9 | 1.3 | 0.94 (257/274) |
| kNN k=10 | 0.5 | 13.5 | 0.35 (13/37) | 27% | +9 | 1.8 | 0.94 (257/274) |
| kNN k=10 | 0.6 | 8.8 | 0.55 (12/22) | 33% | +7 | 2.1 | 0.93 (255/274) |
| kNN k=25 | 0.4 | 15.1 | 0.34 (13/38) | 33% | +9 | 1.6 | 0.94 (257/274) |
| kNN k=25 | 0.5 | 10.1 | 0.47 (14/30) | 21% | +8 | 2.1 | 0.93 (256/274) |
| kNN k=25 | 0.6 | 6.1 | 0.39 (7/18) | 22% | +6 | 2.6 | 0.93 (254/274) |
| kNN k=50 | 0.4 | 13.5 | 0.36 (14/39) | 24% | +8 | 1.6 | 0.93 (256/274) |
| kNN k=50 | 0.5 | 9.5 | 0.36 (10/28) | 22% | +8 | 2.2 | 0.93 (256/274) |
| kNN k=50 | 0.6 | 5.3 | 0.62 (10/16) | 20% | +7 | 3.5 | 0.93 (255/274) |
| kNN k=25, other crossing only | 0.4 | 15.7 | 0.05 (2/37) | 37% | +1 | 0.2 | 0.91 (249/274) |
| kNN k=25, other crossing only | 0.5 | 14.3 | 0.15 (6/41) | 24% | +3 | 0.6 | 0.92 (251/274) |
| kNN k=25, other crossing only | 0.6 | 9.3 | 0.15 (4/27) | 23% | +1 | 0.3 | 0.91 (249/274) |
| kNN k=25, same camera setup only | 0.4 | 15.4 | 0.28 (11/39) | 33% | +8 | 1.4 | 0.93 (256/274) |
| kNN k=25, same camera setup only | 0.5 | 10.9 | 0.40 (14/35) | 15% | +9 | 2.2 | 0.94 (257/274) |
| kNN k=25, same camera setup only | 0.6 | 7.2 | 0.55 (11/20) | 26% | +7 | 2.6 | 0.93 (255/274) |

## Which real events the queues add (of the 26 alarm-worthy clips YOLO + geometry misses)

- LR (published) adds 8, LR v4 9, kNN k=25 8.
- Both LR (published) and kNN: 8; only LR: 0; only kNN: 0; either: 8 (cumulative recall 0.93).
- Still missed by YOLO and both queues: 18.

| Clip | Class | Start–end (s) | LR (published) | kNN k=25 |
|---|---|---|---|---|
| 10th_DSCF0270 | close | 87–107 | yes | yes |
| 10th_DSCF0302 | close | 352–374 | yes | yes |
| 10th_DSCF0302 | close | 389–393 |  |  |
| 10th_DSCF0302 | close | 406–412 | yes | yes |
| 10th_DSCF0315 | close | 483–497 |  |  |
| 10th_DSCF0348 | close | 59–64 |  |  |
| 10th_DSCF0348 | close | 151–161 |  |  |
| 10th_DSCF0348 | close | 277–283 |  |  |
| 10th_DSCF0348 | on | 469–474 |  |  |
| 10th_DSCF0390 | close | 227–231 | yes | yes |
| 10th_DSCF0390 | close | 369–373 |  |  |
| bicentennial_DSCF0009 | close | 204–208 |  |  |
| bicentennial_DSCF0009 | on | 421–426 |  |  |
| bicentennial_DSCF0017 | close | 0–5 |  |  |
| bicentennial_DSCF0017 | close | 514–519 |  |  |
| bicentennial_DSCF0053 | on | 177–181 |  |  |
| bicentennial_DSCF0064 | close | 368–379 |  |  |
| bicentennial_DSCF0066 | close | 109–124 |  |  |
| bicentennial_DSCF0066 | close | 341–346 | yes | yes |
| bicentennial_DSCF0066 | close | 350–355 | yes | yes |
| bicentennial_DSCF0066 | on | 377–382 | yes | yes |
| bicentennial_DSCF0066 | close | 444–448 | yes | yes |
| bicentennial_DSCF0383 | close | 274–285 |  |  |
| bicentennial_DSCF0383 | on | 442–447 |  |  |
| bicentennial_DSCF0384 | on | 564–572 |  |  |
| bicentennial_DSCF0385 | close | 88–93 |  |  |

Union of the two queues: 16.4 items/h, precision 0.23 (13/56), +8 events.

