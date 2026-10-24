# E34: pooling the V-JEPA 2 zone patches (v4 labels, leave-one-recording-out)

Seconds with at least one area patch under a YOLO vehicle box (any frame within +-1 s): clear 40%, traffic 99%, close 98%, on 100%; under a box's bottom quarter: clear 38%, traffic 99%, close 98%, on 100%.

| Pooling | Classifier | AUC danger vs safe | vs normal traffic | On the tracks vs too close (LR on danger seconds) | CHECK: events added · items/h · per 10 items | YOLO + CHECK recall |
|---|---|---|---|---|---|---|
| area mean | logistic regression | 0.950 | 0.907 | 0.731 | +10 · 17.0 · 1.6 | 0.93 |
| area mean | kNN k=50 | 0.933 | 0.889 | 0.731 | +12 · 8.5 · 3.8 | 0.94 |
| area median | logistic regression | 0.955 | 0.913 | 0.728 | +13 · 17.2 · 2.0 | 0.95 |
| area median | kNN k=50 | 0.933 | 0.889 | 0.728 | +12 · 8.5 · 3.8 | 0.94 |
| area max | logistic regression | 0.959 | 0.918 | 0.707 | +13 · 16.4 · 2.1 | 0.95 |
| area max | kNN k=50 | 0.948 | 0.903 | 0.707 | +10 · 6.1 · 4.3 | 0.93 |
| area mean+max (E32) | logistic regression | 0.958 | 0.920 | 0.722 | +12 · 15.9 · 2.0 | 0.94 |
| area mean+max (E32) | kNN k=50 | 0.943 | 0.900 | 0.722 | +14 · 6.9 · 5.4 | 0.95 |
| area median+max | logistic regression | 0.959 | 0.921 | 0.720 | +12 · 14.6 · 2.2 | 0.94 |
| area median+max | kNN k=50 | 0.943 | 0.900 | 0.720 | +14 · 7.4 · 5.0 | 0.95 |
| box: mean+max | logistic regression | 0.967 | 0.931 | 0.728 | +11 · 13.3 · 2.2 | 0.94 |
| box: mean+max | kNN k=50 | 0.951 | 0.895 | 0.728 | +11 · 9.8 · 3.0 | 0.94 |
| footprint: mean+max | logistic regression | 0.966 | 0.928 | 0.735 | +11 · 12.2 · 2.4 | 0.94 |
| footprint: mean+max | kNN k=50 | 0.952 | 0.899 | 0.735 | +12 · 9.0 · 3.5 | 0.94 |
| area mean+max + box mean+max | logistic regression | 0.965 | 0.929 | 0.726 | +16 · 14.1 · 3.0 | 0.96 |
| area mean+max + box mean+max | kNN k=50 | 0.950 | 0.899 | 0.726 | +11 · 10.3 · 2.8 | 0.94 |

The on-vs-close column uses the same pooling with a classifier trained on danger seconds only; it does not depend on the danger classifier in that row. YOLO + geometry alone: recall 0.90 at 2.1 false alarms/h.

## What it shows

- **Median instead of mean changes nothing.** The two vectors correlate at 0.997 per second (the zone patches of one
  second are similar), so logistic regression moves by 0.005 AUC and kNN finds the same neighbours.
- **Pooling only under the vehicle helps a little for danger vs safe.** Box-only and footprint-only pooling give the best
  AUC (0.967 / 0.966 against 0.958 for E32's area mean+max), and the best danger-vs-normal-traffic AUC (0.931 / 0.928).
- **It does not fix "on the tracks" vs "too close".** Every pooling stays at 0.71–0.74; the footprint is best at 0.735
  (E32 pooling 0.722). V-JEPA features do not carry where the wheels are relative to the rails; the geometry stays the
  tool for that (E8 rule; learned geometry classifier F1 0.82, `v4_checks/learned_v4_results.md`).
- **For the CHECK queue, pooling over the whole zone stays best.** kNN on area mean+max: +14 events at 6.9 items/h
  (5.4 per 10 items). Box-only: +11 at 9.8/h. The events the queue exists for are those where YOLO's box is wrong (a car
  cut off by the image edge, a car in glare), so features taken only under YOLO's boxes share YOLO's blind spots.
- **Most events: area + box with logistic regression:** +16 events beyond YOLO, total recall 0.96 (the highest so far),
  at 14.1 items/h (3.0 per 10 items). The choice between this and kNN area mean+max is recall against reviewer time.
  Both were picked on the same recordings.
- Nearly every danger and traffic second has a YOLO box over a zone patch (98–100%); 40% of clear seconds do too, because
  a patch reaches beyond the drawn zone and catches vehicles passing next to it.
