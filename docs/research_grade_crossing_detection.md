# Literature review: video detection of stopped vehicles and obstructions at grade crossings

Compiled 2026-09-30 to support the redesign. Peer-reviewed vs vendor/preprint is noted where it
matters. Numbers are as reported by the sources.

## Grade-crossing systems from video
- **Volpe GCTD (FRA RR 22-04, 2022).**
  - **Method:** Mask R-CNN for the crossing ROI and objects, a SqueezeNet "crossing activated" classifier, SORT tracking.
  - **Results:** about 100% recall on 8 clips but **~30% false positives on some videos**; ~5 fps on a GPU at full HD.
  - **Limits:** COCO classes only.
- **Rutgers AI trespass detection (Zaman, Ren, Liu; TRR 2019; FRA ORD-24/09, 2024).**
  - **Scale:** 27k+ hours, 29k+ events.
  - **Limits:** every detection was validated by hand, so no false-alarm rate is published.
- **RC-SAFE (Tang, Wang, Qian; TRR 2023).** Weakly supervised foreground segmentation of "anything that doesn't belong", moving or static. Class-agnostic.
- **Pamuła & Pamuła (Sensors 2021).**
  - **Method:** a CNN classifies 120×120 patches inside the zone as occupied or empty.
  - **Results:** recall 0.98, precision 0.94.
  - **Why it matters:** class-agnostic by construction.
- **Carletti et al. (JAIHC 2025).**
  - **Method:** people and vehicle detection plus a barrier open/closed network that suppresses alarms while the crossing is open.
  - **Results:** precision 0.98, recall 0.88 on 52 YouTube videos.
- **Clemson C2M2 (2024), UTRGV UTCRS (2024), Al Amin et al. (arXiv 2403.11060):** portable or edge systems; little false-alarm reporting.
- **Gap:** no study reports false alarms per hour on continuous 24/7 crossing video, and there is no public fixed-camera
  benchmark for stalled vehicles or unknown objects on the tracks.

## Stopped-object detection
- **Adaptive background subtraction absorbs stopped objects into the background.**
  - **Classical fix:** dual long- and short-term backgrounds (Porikli, MERL 2007) and selective update.
  - **Detection:** persistence timers on "static foreground", then verification.
- **AI City Challenge stalled-vehicle track:**
  - 2020 winner (Baidu, CVPRW): F1 98.5%, using box- and pixel-level tracking.
  - 2021 winner (CVPRW): models a background in which moving cars vanish and stopped cars stay, then detects on that background. F1 0.952.
- **BSUV-Net 2.0 (IEEE Access 2021):** feeds the network an empty background plus a recent background; robust to intermittently static objects.

## Open-set / open-vocabulary detection
- **Detectors:** YOLO-World (CVPR 2024), YOLOE (ICCV 2025, prompt-free mode), Grounding DINO 1.5 Edge (~10.7 fps on Orin NX).
- **Video segmentation:** SAM-2 / EdgeTAM.
- **Best use:** as a verifier or labeller of change-detected candidates; "debris" is not a well-posed prompt.
- **Change in feature space:** AnyChange (NeurIPS 2024). Anomaly segmentation: SegmentMeIfYouCan (NeurIPS 2021).

## Gate arms
- **Systems that model gate state:** Carletti 2025 and Volpe (crossing-activation classifier).
- **Patents:** gate-lamp arc tracking (US10899374B2); barrier checking from train cameras (Siemens, US12077199B2).
- **Engineering recipe:**
  - a sweep mask while the arm moves;
  - separate references for gates up and gates down;
  - never suppress all alarms while the gates are up.

## Tracking
- **BoT-SORT** (ByteTrack + camera-motion compensation) suits pole shake.
- **DeepSORT re-identification** adds little for blob tracks.
- **Dwell time** is more robust as per-cell or per-location persistence than per track ID. That was
  confirmed here: ID-free stationarity gave +9 points of recall over tracker IDs.

## Sensors and commercial systems (context)
- **Italy (RFI):** PAI-PL radar/laser obstacle detection; GCF LCP v3.0 77 GHz radar, SIL4.
- **Laser:** IHI 3D laser.
- **Camera:** Hitachi IARO (single camera plus DL, Adif-certified 2025, no metrics published).
- **Analytics:** Nokia Scene Analytics, Vossloh Level Crossing Vision.
- **US radar:** Island Radar stopped-on-tracks radar; FRA evaluation of Wavetronix.

## Datasets
- **Railway:** RailSem19 (onboard), OSDaR23 (onboard multi-sensor), RailGoerl24 (persons), RAIL-BENCH (2026).
- **Background subtraction:** CDnet 2014 (fixed cameras, including intermittent object motion).
- **None** covers fixed-camera crossing stops with continuous negatives. `railway_crossing_stops_v2` is a first step.

## Key references
Bedini Jacobini & Ngamdung, FRA RR 22-04 (2022) · Zaman et al., DOT/FRA/ORD-24/09 (2024) · Tang,
Wang, Qian, TRR 2677(9) (2023) · Pamuła & Pamuła, Sensors 21(18) (2021) · Carletti et al., JAIHC
doi:10.1007/s12652-025-04987-z (2025) · Porikli, MERL TR2007-040 · Li et al., CVPRW 2020 (AI City) ·
Zhao et al., arXiv 2105.03827 (2021) · Tezcan et al., BSUV-Net 2.0, arXiv 2101.09585 · Cheng et al.,
YOLO-World, CVPR 2024 · Wang et al., YOLOE, arXiv 2503.07465 · Grounding DINO 1.5, arXiv 2405.10300 ·
Aharon et al., BoT-SORT, arXiv 2206.14651 · Zendel et al., RailSem19, CVPRW 2019 · Tagiew et al.,
OSDaR23, arXiv 2305.03001.
