# Results (2026-09-30)

## Synthetic scenes (exact ground truth, `pytest -q`: 32 tests pass)

| Scene | Expected | Result |
|---|---|---|
| empty, 20 s | CLEAR | CLEAR throughout |
| car passes through (~1.5 s in zone) | no alarm | CLEAR |
| bumper-to-bumper traffic, 25 s | no alarm | CLEAR (stability gate) |
| car stops 22 s | ALARM ≈ 10 s after stopping, then clear | ALARM at +11 s, cleared after it left |
| car stops **10 min** | ALARM held throughout | ALARM held 596 s |
| 30×24 px unknown debris | ALARM, label `unknown` | ALARM at +11 s |
| lighting ramp to 0.55×, then jump to 1.2× | no alarm | CLEAR |
| cloud shadow + stationary pole shadow | no alarm | CLEAR |
| camera jitter (±2.5 px, ±0.2°) + stopped car | one ALARM, no DEGRADED | as expected |
| same scene at 5 and 20 fps | same alarm time | within 0.5 s |
| detected car in front of the zone (occluder) | no alarm | CLEAR |
| train covering the zone | TRAIN, no alarm | as expected |

**Absorption demo** (`benchmarks/absorption_demo.py --stop 180`, 10 fps). The
car's blob is lost by MOG2 **5 s** after stopping and by KNN **8 s** after
(OpenCV defaults, standing in for SuBSENSE, which can't be built on this
Mac). The occupancy monitor holds ALARM for the full 180 s. Run it where
`pybgs` is installed to get the real SuBSENSE figure.

## Team clips (8 clips, 7.9 min, hand-drawn zones, `benchmarks/run_benchmark.py`)

Positives: clip01 (SUV on the crossing for ~25 s before a train), and
clip07/clip08 (the same van, trapped ~3 s before a train hits it, filmed by
two cameras). Negatives: clips 02–06, normal operation with gate cycles and
trains. clip06 also has a car waiting in front of the zone.

| Configuration | clip01 SUV | clip07/08 (3 s stop) | False alarms | …of which gates down | Slowest clip |
|---|---|---|---|---|---|
| occupancy only (no detector) | alarm at +26 s ¹ | missed | 12 | 12 | 72 fps |
| **+ YOLO11n (COCO) + ByteTrack** | **alarm at +10.2 s** | missed | 13 | 12 | 41 fps |
| + detector, 3 s alarm | alarm at +3.2 s | missed ² | 33 | 31 | 43 fps |

¹ The SUV manoeuvres on the crossing. The occupancy path only accrues time
while a cell is still, so without a detector the alarm comes late. With the
detector, the track path counts time in the zone, moving or not.
² The train reaches the van ~3 s after it stops, and the stability gate adds
~1 s. An earlier version without the stability gate caught clip08 at 3 s but
false-alarmed on traffic streams. This is the trade-off to decide.

Speeds are processing only, on a laptop CPU, at 640 px width.

### What the false alarms are

- **Gates down: 12 of 13 (default configuration).** On these low-angle videos
  the lowered, striped arms lie across the rails in the image and stay down
  for 40–80 s per train. This is the gate handling that was deliberately
  deferred. It's the largest remaining problem, and the fix is known: a
  gates-down reference plus a sweep mask keyed on gate state.
- **1 other:** clip02 at 72 s, a queue of cars creeping over the crossing just
  after the train. That's borderline; vehicles standing on the tracks in a
  queue are a real hazard.
- Before the fixes made during this work, the same clips produced 25 false
  alarms without the detector and 19 with it, from traffic streams, parked
  cars overlapping the zone in the image, a car occluding the zone, and trains.

### Caveats

- Only 7.9 minutes of footage and 3 positive events (2 of them the same
  event). These numbers show behaviour, not rates. False alarms per hour needs
  hours of unedited footage per camera, including night and rain.
- The zones are hand-drawn on YouTube footage, and many are thin, 20–25 px
  bands. The references are bootstrapped (no verified-empty frames).
