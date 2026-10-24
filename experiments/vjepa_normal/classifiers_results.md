# E32: classifiers on V-JEPA 2 (and ResNet-18) features, dataset v4

Per second, leave-one-recording-out (each recording predicted by a model trained on the other 22). Danger = too close or on the tracks. Alarm = score >= threshold for 3 s (0.5 probability; 0 for the SVM). CHECK = such stretches with no YOLO + geometry alarm (+-1 s): real events added beyond YOLO (YOLO alone: 0.90 recall, 2.1 false/h).

## V-JEPA 2

Labelled seconds: clear 3461, traffic 1343, close 2430, on 1704.

| Classifier | AUC danger vs safe | vs normal traffic | vs clear | Alarm: recall · false/h | CHECK: events added · items/h · precision on labelled clips | YOLO + CHECK recall | Time |
|---|---|---|---|---|---|---|---|
| logistic regression (E29) | 0.958 | 0.920 | 0.973 | 0.89 · 13.5 | +12 · 15.9 · 17% (10/58) | 0.94 | 9 s |
| linear SVM | 0.955 | 0.914 | 0.971 | 0.89 · 14.1 | +12 · 16.2 · 18% (11/60) | 0.94 | 43 s |
| k-nearest neighbours | 0.943 | 0.901 | 0.959 | 0.82 · 6.9 | +13 · 11.9 · 36% (13/36) | 0.95 | 8 s |
| random forest | 0.965 | 0.924 | 0.981 | 0.90 · 8.8 | +11 · 11.9 · 27% (11/41) | 0.94 | 271 s |
| gradient boosting | 0.964 | 0.925 | 0.980 | 0.88 · 9.5 | +9 · 11.9 · 22% (9/41) | 0.93 | 514 s |
| MLP | 0.964 | 0.930 | 0.978 | 0.90 · 10.6 | +10 · 12.2 · 21% (9/42) | 0.93 | 90 s |
| logistic regression, 3 s of context | 0.965 | 0.932 | 0.978 | 0.92 · 11.1 | +12 · 14.6 · 20% (10/50) | 0.94 | 26 s |
| attentive probe | 0.966 | 0.932 | 0.979 | 0.91 · 7.7 | +4 · 10.1 · 15% (5/34) | 0.91 | 633 s |

Trained on one crossing, tested on the other (AUC danger vs safe):

| Classifier | 10th → bicentennial | bicentennial → 10th |
|---|---|---|
| logistic regression (E29) | 0.803 | 0.760 |
| gradient boosting | 0.775 | 0.852 |

## ResNet-18

Labelled seconds: clear 3461, traffic 1343, close 2430, on 1704.

| Classifier | AUC danger vs safe | vs normal traffic | vs clear | Alarm: recall · false/h | CHECK: events added · items/h · precision on labelled clips | YOLO + CHECK recall | Time |
|---|---|---|---|---|---|---|---|
| logistic regression (E29) | 0.937 | 0.891 | 0.955 | 0.91 · 14.9 | +7 · 19.9 · 13% (7/54) | 0.92 | 2 s |
| gradient boosting | 0.941 | 0.905 | 0.955 | 0.92 · 15.4 | +9 · 15.1 · 21% (9/43) | 0.93 | 528 s |
| logistic regression, 3 s of context | 0.942 | 0.902 | 0.957 | 0.92 · 13.5 | +7 · 18.3 · 15% (8/52) | 0.92 | 9 s |
| attentive probe | 0.954 | 0.899 | 0.975 | 0.93 · 7.2 | +8 · 8.5 · 28% (8/29) | 0.93 | 489 s |

Trained on one crossing, tested on the other (AUC danger vs safe):

| Classifier | 10th → bicentennial | bicentennial → 10th |
|---|---|---|
| logistic regression (E29) | 0.807 | 0.750 |
| gradient boosting | 0.923 | 0.708 |

## What it shows

- The choice of classifier changes per-second separation little: AUC 0.94–0.97 on V-JEPA 2 and 0.94–0.95 on ResNet-18.
  E29's logistic regression was already within 0.01 of the best.
- As a standalone alarm, the attentive probe is best on both backbones (V-JEPA 0.91 at 7.7 false/h, ResNet 0.93 at 7.2/h,
  against 13.5–14.9/h for logistic regression). That is still far from YOLO + geometry (0.90 at 2.1/h).
- The best standalone alarm is not the best CHECK queue. On V-JEPA the probe agrees with YOLO and adds only 4 events.
  k-nearest neighbours adds the most (+13) at the fewest items (11.9/h), and the most of them are real (36% vs 17% for
  logistic regression). A CHECK queue wants a model that is wrong in different places from YOLO, not one that copies it.
- Trained on one crossing and tested on the other, AUC drops to 0.71–0.92 for every classifier on both backbones. The
  limit is the features shifting between sites, not the classifier on top.
- V-JEPA 2 stays slightly ahead of ResNet-18 on AUC for each classifier, but the ResNet probe makes a cleaner CHECK queue
  (+8 at 8.5/h, 28% real) than the V-JEPA probe.

Note: run V-JEPA and ResNet as separate processes (`classifiers.py vjepa`, `classifiers.py resnet`). In one process,
scikit-learn's gradient boosting hung in OpenMP after the attentive probe had loaded PyTorch.

Follow-up (`experiments/deployment_tests/check_queue_models_results.md`): in the full confidence-level pipeline, kNN's added
events are a subset of the published logistic-regression queue's 14 (cached v3 classifier). Its gain is fewer items for
the same events (k=50, threshold 0.6: 6.9 items/h instead of 14.6), and only with memory from the same camera setup.
