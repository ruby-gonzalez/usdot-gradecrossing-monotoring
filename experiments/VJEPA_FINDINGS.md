# V-JEPA 2 feature check (2026-09-30)

Model: `facebook/vjepa2-vitl-fpc64-256` (ViT-L, 300M, frozen), 16 frames × every 4th frame (~2.1 s)
per window, one window per second, 8 team clips → 460 windows (414 scored; 46 near a label change
excluded). Features: the encoder's patch tokens mean-pooled over the danger zone ("zone") or the whole
frame ("global"); baseline = simple colour/texture/motion statistics. Scripts: `vjepa_features.py`,
`vjepa_analysis.py`. Plots: `vjepa_map.png`, `vjepa_distance.png`.

Leave-one-clip-out 5-NN, balanced accuracy (chance 0.25). Classes: normal 42, gates_down 198, train 149,
stopped 25 windows.

| Features | raw | per-camera normalised | train recall | gates_down recall | normal recall | stopped recall |
|---|---|---|---|---|---|---|
| V-JEPA zone | 0.50 | 0.45 | 0.93 / 0.97 | 0.71 / 0.69 | 0.31 / 0.14 | 0.04 / 0.00 |
| V-JEPA global | 0.47 | 0.52 | 0.78 / 0.98 | 0.94 / 0.87 | 0.14 / 0.24 | 0.00 / 0.00 |
| baseline | 0.24 | 0.51 | 0.77 / 0.93 | 0.01 / 0.14 | 0.14 / 0.93 | 0.04 / 0.04 |

Findings:
- **Train**: clearly separated on unseen cameras (0.93–0.98), and the largest jump in
  "distance from this camera's normal" (0.15–0.24).
- **Gates down vs normal**: partly. V-JEPA recognises gates-down windows on unseen cameras far better
  than the baseline, but mostly mislabels "normal" as gates_down. With 198 vs 42 windows, the recall
  is inflated by class imbalance.
- **Stopped vehicle**: not testable with this data. Its windows come from clip01 and from clip07/08
  (one event seen by two cameras). With clip01 held out only ~4 windows remain, and clip01 has no
  clean "empty" window to compare against.
- **Pooled features dilute small objects.** A car occupies a small part of the zone; its distance
  signal (clip07/08 ≈ 0.08) is the same size as gates lowering (up to 0.10). Localised (per-token)
  comparison is needed; that's what V-JEPA 2.1's dense features target.
- Raw features cluster **by camera** first, and the event is second.
