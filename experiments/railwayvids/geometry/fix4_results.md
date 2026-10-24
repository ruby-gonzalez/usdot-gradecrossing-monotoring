# E35: wheels as the footprint (Grounding DINO base, zero-shot, on a Colab T4)

1362 stops near the zone, 3 crops each. Stops with at least one wheel kept: score >= 0.25: 1275 (94%, median 2 wheels), score >= 0.30: 1198 (88%, median 1 wheels), score >= 0.35: 860 (63%, median 1 wheels). Other stops keep the E8 box footprint. Scored exactly as E8 / E16 (v4 labels, 3.8 h).

## On-track policy (alarm only on the tracks)

| Footprint | Recall | False/h | Precision | F1 | 10th: recall / false/h | bicentennial: recall / false/h |
|---|---|---|---|---|---|---|
| box (E8) | 0.73 (85/117) | 3.4 | 0.84 | 0.78 | 0.76 / 4.4 | 0.69 / 2.5 |
| wheels, score >= 0.25 (box if none) | 0.58 (68/117) | 2.1 | 0.87 | 0.70 | 0.62 / 3.3 | 0.55 / 1.0 |
| wheels, score >= 0.30 (box if none) | 0.56 (65/117) | 2.1 | 0.86 | 0.68 | 0.62 / 3.3 | 0.50 / 1.0 |
| wheels, score >= 0.35 (box if none) | 0.46 (54/117) | 2.1 | 0.83 | 0.59 | 0.45 / 2.8 | 0.47 / 1.5 |
| wheels or box, score >= 0.25 | 0.75 (88/117) | 4.0 | 0.82 | 0.79 | 0.76 / 5.0 | 0.74 / 3.1 |
| wheels or box, score >= 0.30 | 0.73 (85/117) | 4.0 | 0.82 | 0.77 | 0.76 / 5.0 | 0.69 / 3.1 |
| wheels or box, score >= 0.35 | 0.73 (85/117) | 3.7 | 0.82 | 0.77 | 0.76 / 4.4 | 0.69 / 3.1 |

## Merged policy (on the tracks or too close)

| Footprint | Recall | False/h | Precision | F1 | 10th: recall / false/h | bicentennial: recall / false/h |
|---|---|---|---|---|---|---|
| box (E8) | 0.90 (246/274) | 2.1 | 0.96 | 0.93 | 0.91 / 1.7 | 0.89 / 2.5 |
| wheels, score >= 0.25 (box if none) | 0.77 (211/274) | 1.9 | 0.96 | 0.85 | 0.67 / 1.7 | 0.85 / 2.0 |
| wheels, score >= 0.30 (box if none) | 0.77 (212/274) | 1.6 | 0.97 | 0.86 | 0.68 / 1.7 | 0.85 / 1.5 |
| wheels, score >= 0.35 (box if none) | 0.77 (212/274) | 1.3 | 0.97 | 0.86 | 0.65 / 1.7 | 0.87 / 1.0 |
| wheels or box, score >= 0.25 | 0.90 (246/274) | 2.1 | 0.96 | 0.93 | 0.91 / 1.7 | 0.89 / 2.5 |
| wheels or box, score >= 0.30 | 0.90 (246/274) | 2.1 | 0.96 | 0.93 | 0.91 / 1.7 | 0.89 / 2.5 |
| wheels or box, score >= 0.35 | 0.90 (246/274) | 2.1 | 0.96 | 0.93 | 0.91 / 1.7 | 0.89 / 2.5 |

## What it shows

- **Grounding DINO finds wheels:** at least one on 94% of the stops (score >= 0.25; median 2 per stop), zero-shot, in
  27 minutes for 4,086 crops on a Colab T4 (0.5 compute units).
- **Wheels alone are a worse footprint:** on-track recall 0.73 -> 0.58, merged 0.90 -> 0.77 (fewer false alarms, but far
  more misses).
- **Why:** checked on the 20 on-track stops lost. A vehicle standing across the far rail at the 10th is seen from the
  side; only its near-side wheels are visible, and they sit just outside the rail zone. The far-side wheels and the body
  are over the rails. Wheels mark the camera-side EDGE of the footprint; the footprint goes on about one vehicle width
  (~1.8 m) away from the camera. The box's bottom strip happens to cover that, which is why it does better.
- **Wheels or box** (an alarm if either says so): on-track 0.75 (+3 events) at 4.0 false/h (+0.6); merged unchanged.
- **Next:** extend the wheel line by a vehicle width on the ground, away from the camera. That needs the ground-plane
  geometry (E36, `vanishing_results.md`): wheels give the position and direction, the calibration gives the width in
  pixels at that spot.
