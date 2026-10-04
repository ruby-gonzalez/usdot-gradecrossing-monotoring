# E11: VLM as verifier and describer of YOLO-geometry alarms

Geometry alarms (E8, merged policy, 3.8 h): **209**: real 146, false 20, unlabelled 43. Known real events: 169.

## How the VLM judged the alarms

| Alarm truth | n | VLM confirmed | VLM rejected |
|---|---|---|---|
| real | 146 | 5 (3%) | 141 (97%) |
| false | 20 | 0 (0%) | 20 (100%) |
| unlabelled | 43 | 0 (0%) | 43 (100%) |

## Policies

| System | Alarms/h | Real/h | False/h | Precision | Recall (known events) | Real alarms lost or downgraded |
|---|---|---|---|---|---|---|
| Geometry alone (E8) | 55.4 | 38.7 | 5.3 | 0.88 | 158/169 = 0.93 | 0 |
| Geometry + VLM, veto suppresses | 1.3 | 1.3 | 0.0 | 1.00 | 5/169 = 0.03 | 141 |
| Geometry + VLM, veto downgrades | 55.4 (high priority 1.3) | 38.7 | 5.3 | 0.88 | 158/169 = 0.93 | 141 downgraded (and 20 false alarms downgraded) |

## Position answers vs truth (labelled real alarms)

| Truth | n | over_rails | next_to_rails | away_from_rails | other |
|---|---|---|---|---|---|
| on_track | 88 | 0 | 11 | 77 | 0 |
| too_close | 58 | 0 | 8 | 50 | 0 |

`vehicle_stopped` = true on 26/146 real and 0/20 false alarms (the geometry rule only alarms on vehicles that stood still >= 3 s).

Mean seconds per alarm: 5.9. Unparseable answers: 0.

## Example descriptions (for the operator)

- [real, on_track, VLM rejected] 10th_DSCF0270 @ 327s: silver SUV: The silver SUV is moving forward across the tracks, not stopped, and is positioned away from the rails.
- [real, on_track, VLM rejected] 10th_DSCF0270 @ 354s: SUV: The SUV is moving forward across the tracks and is not stopped on or near them.
- [real, on_track, VLM rejected] 10th_DSCF0270 @ 453s: SUV: The SUV is moving forward across the tracks, not stopped, and is clearly positioned away from the rails.
- [real, on_track, VLM rejected] 10th_DSCF0270 @ 486s: silver SUV: The silver SUV is moving forward and is not stopped on or near the tracks.
- [real, on_track, VLM rejected] 10th_DSCF0302 @ 32s: sedan: Vehicle 1 is moving forward and remains at a safe distance from the railway tracks throughout the sequence.
- [false, safe, VLM rejected] 10th_DSCF0302 @ 139s: white SUV: The white SUV is moving forward and is not stopped on or near the tracks.
- [false, safe, VLM rejected] 10th_DSCF0302 @ 554s: SUV: Vehicle 1 is an SUV that is moving forward and is not stopped on or near the tracks.
- [false, safe, VLM rejected] 10th_DSCF0315 @ 199s: white SUV: The white SUV is moving across the tracks and is not stopped on or near them.
- [false, safe, VLM rejected] 10th_DSCF0320 @ 71s: SUV: The SUV is moving forward and is not stopped on or near the tracks.
- [false, safe, VLM rejected] 10th_DSCF0373 @ 289s: silver sedan: The silver sedan is moving across the tracks and is not stopped on or near them.
