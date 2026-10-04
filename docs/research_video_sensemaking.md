# Video sense-making with vision-language models: options for grade-crossing alarms

Research summary, 2026-10-03. Peer-reviewed / preprint / vendor status is given for each source.
Not yet tested on our data. This is the plan for the next experiment.

## What it is
"Video sense-making" today mostly means **video-language models (VLMs / video-LLMs)**.
- **How they see video:** a vision encoder turns a handful of sampled frames into tokens, and a
  language model answers a text question about them. Nothing watches the stream continuously.
- **What they answer:** free-form questions ("is a vehicle stopped on the tracks?", "what is the
  object on the rails?"), captions, rough timestamps, JSON.
- **Out of the box:** no pre-training is needed, and zero-shot use needs no training at all.
- **Examples:**
  - open: Qwen2.5-VL / Qwen3-VL, InternVL3, VideoLLaMA3, NVIDIA Cosmos Reason 2 (2B/8B, built on Qwen3-VL);
  - cloud: Gemini (1 fps by default, ~66–258 tokens per frame), GPT-class models, Twelve Labs.

## How well they work out of the box (and where they fail)
- **Fine geometry is a known weakness.** That's exactly our "on the rail vs just before it" boundary.
  - "Vision language models are blind" (ACCV 2024): frontier VLMs average 58% on trivial line and box tasks.
  - VSI-Bench (CVPR 2025): spatial reasoning is the main bottleneck.
  - VideoHallucer (2024): hallucination is widespread.
- **Training-free anomaly detection** (frame-level AUC on UCF-Crime, not alarm precision):
  - LAVAD (CVPR 2024) 80.3;
  - VERA (CVPR 2025, frozen InternVL2-8B with learned guiding questions) 86.6;
  - AnyAnomaly (WACV 2026, user-written anomaly text, the closest to our setting) 80.7, at 24 fps of video with Qwen2.5-VL-7B under vLLM;
  - ASK-Hint (preprint) 89.8.
- **Small open VLMs as alarm classifiers, zero-shot:** results vary wildly.
  - Binary violence detection: 82–86% accuracy with **8.5–24.5% false positives** (Benschop et al., preprint 2025).
  - Clip-level F1 from 0.01 to 0.82 depending on the backbone (Borodin et al., J. Imaging 2025).
- **Traffic:**
  - TAR-Bench (2026 preprint, NVIDIA co-authors): no model exceeds 40% without in-domain training.
  - A **YOLO11x + BoT-SORT → Qwen3-VL-32B** cascade beat prior zero-shot accident detection: 0.504 vs 0.412 (Saha et al., preprint 2026).
- **Railways:**
  - A VLM "multi-expert" for obstacles on tracks: F1 0.897, 5 points over a CNN alone (Springer LNCS 2025; details unverified).
  - **No published work uses VLMs for wayside "vehicle stopped on the crossing" detection.** That would be a new contribution.

## How it is used in practice: a cascade
A detector, tracker or rule triggers an event, and the VLM verifies or describes it.
- **NVIDIA VSS Public Safety blueprint:** a detector + tracker + behaviour rules raise alerts, and
  Cosmos Reason verifies them (vendor; no accuracy figures).
- **Visual prompting helps.** Draw the rail band, the "too close" buffer and the candidate box onto the frames:
  - Set-of-Mark (2023): overlay marks and refer to regions by ID;
  - ViP-LLaVA (CVPR 2024): marks drawn on the RGB image act as region prompts.
- **Prompts:** ask decomposed questions, return structured JSON, and use temperature 0.

## If zero-shot is not enough: fine-tuning
- **LoRA (rank 8) on ~1.6k clips** raised compact VLMs from F1 0.01–0.82 to **0.89–0.92**, at 2.3–8.8 s per
  clip on an RTX 4060 Ti (Borodin et al. 2025).
  - Our 355 clips is about a fifth of that, so expect gains but check overfitting with leave-one-site-out.
- **Domain post-training:** about +20 points in TAR-Bench with 44k auto-labelled traffic Q&A.
- **RL (GRPO) on a binary reward** is possible after SFT (VideoChat-R1, Vad-R1).

## Speed and edge hardware
- **Per-second VLM inference on every camera is not realistic on Jetson Orin.**
  - Small INT4 VLMs decode 45–100 tok/s on AGX Orin; the published benchmarks are image-only, with no end-to-end video numbers.
  - Estimate: **~1–3 s per triggered event** for a 2–4B model, and more for 7–8B models.
- **Cloud verification costs very little:** roughly $0.0002–0.0006 per call. Evaluating all 355 clips costs well under $1 per configuration.

## Recommended plan for this project
1. **Keep YOLO + footprint geometry** (F1 0.94) as the trigger and timer. Use the VLM for meaning,
   not for distances to the rail.
2. **Zero-shot on all 355 clips**, with no training:
   - **Models:** Qwen3-VL-8B and Cosmos-Reason2-8B (vLLM, 24–48 GB GPU), a 2–4B variant for edge, and a Gemini Flash-class model as a cloud ceiling.
   - **Input:** 8–16 frames over 4–6 s, at about 720p.
   - **Overlays:** the rail band in red, the buffer in amber, the candidate box with its ID.
   - **Prompt:** JSON, for example `{in_red_zone, in_amber_zone, object_type, moving_during_clip, is_shadow_or_reflection, confidence, evidence}`.
3. **Two modes:**
   - **(a) Standalone:** compare its F1 with 0.94.
   - **(b) Verifier on the pipeline's alarms:** measure false alarms removed and real alarms vetoed.
     A veto should lower priority or route to a human, not silently suppress.
4. **Evaluate like the other experiments:**
   - by site and by condition (night, storm);
   - ablations: overlay vs none, 4/8/16 frames, model size;
   - **freeze the prompt on one site, test on the other.**
5. **Fine-tune (LoRA on Qwen3-VL-2B/4B or Cosmos-Reason2-2B)** if:
   - standalone F1 is below ~0.90;
   - the verifier vetoes more than 1–2% of true alarms;
   - or night or storm performance collapses.
6. **Unknown objects:** VLMs and open-vocabulary detectors (YOLOE, SAM 3, Grounding DINO) can name an
   object once a class-agnostic change detector has found it in the rail band. Staged or composited
   debris clips are needed to measure this.

## References
Zanella et al., LAVAD, CVPR 2024 · Ye, Liu, He, VERA, CVPR 2025 (arXiv 2412.01095) · Yang et al.,
AnomalyRuler, ECCV 2024 · Ahn et al., AnyAnomaly, WACV 2026 (arXiv 2503.04504) · Cai et al., HiProbe-VAD,
ACM MM 2025 · Zou et al., ASK-Hint, arXiv 2510.02155 · Benschop et al., arXiv 2510.23190 · Borodin et al.,
J. Imaging 2025 (arXiv 2603.13306) · Zhang et al., TAR-Bench, arXiv 2608.10317 · Saha et al., arXiv
2608.08867 · "Leveraging VLMs for Improving Detection of Obstacles on Railway Tracks", Springer LNCS 2025
· Yang et al., Set-of-Mark, arXiv 2310.11441 · Cai et al., ViP-LLaVA, CVPR 2024 · Rahmanzadehgervi et al.,
"Vision language models are blind", ACCV 2024 · Yang et al., VSI-Bench, CVPR 2025 · VideoHallucer, 2024 ·
VideoChat-R1, arXiv 2504.06958 · Huang et al., Vad-R1, NeurIPS 2025 · Qwen3-VL tech report, arXiv
2511.21631 · Wang et al., YOLOE, ICCV 2025 · Carion et al., SAM 3, ICLR 2026 · NVIDIA VSS Public Safety
docs; Cosmos Reason2 model card; TensorRT-Edge-LLM benchmarks; Gemini API video docs (vendor).
