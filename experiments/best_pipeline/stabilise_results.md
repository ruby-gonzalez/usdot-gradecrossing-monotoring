# E45: frame stabilisation (registration to the empty reference) before the Track 1 stop rule

| Recording | Shake: median / 95th pct shift (px) | Frames registered / held / failed | Recall without -> with | False alarms without -> with | On-track recall without -> with |
|---|---|---|---|---|---|
| 10th_DSCF0348 | 0.6 / 2.7 | 2910 / 92 / 0 | 15/19 -> 14/19 | 0 -> 0 | 4/7 -> 4/7 |
| 10th_DSCF0344 | 0.3 / 1.0 | 3002 / 0 / 0 | 13/13 -> 13/13 | 1 -> 1 | 3/7 -> 3/7 |
| 10th_DSCF0315 | 0.1 / 0.3 | 3002 / 0 / 0 | 12/13 -> 12/13 | 1 -> 1 | 1/2 -> 1/2 |
| bicentennial_DSCF0384 | 0.1 / 0.2 | 2999 / 3 / 0 | 21/21 -> 21/21 | 1 -> 1 | 2/3 -> 2/3 |

## What it shows

- **The camera hardly moves, even in the storm.** In 10th_DSCF0348 the frame shifts 0.6 px (median) and 2.7 px (95th
  percentile) against the empty view, at most 10 px; around the four storm misses at most 3-5 px, against car boxes 60-150
  px tall. That changes a box's IoU with its first position by a few percent, far from the 0.5 limit.
- **Stabilising does not help:** the same recall on the calm recordings, and one event fewer in the storm (15 -> 14 of
  19), as the moved box corners slightly change one footprint. No false alarm removed.
- **So E42's 'storm shake' misses are not camera shake.** In the storm the boxes themselves flicker and jump (rain, wind,
  spray, wipers of the waiting cars), and the stops there are short (1-2.4 s). Fixes would be on the detector side (a
  tracker that bridges missing boxes, E44) or in the labels (stops under 3 s are not alarm-worthy by the rule).
- Rejected for the pipeline. The aligner is still useful as a health check (a camera knocked out of position).
