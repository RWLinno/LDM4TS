# EXPERIMENT_PLAN.md

Phase 4 tiered experiment plan. Reconstructed + refined 2026-08-04 (git-tracked).
NOTHING large launches until author confirms the budget/queue.

## Compute basis (measured)

- Hardware: 2x A800-80GB (GPU 1 free; GPU 0 partially shared). Author confirmed both usable.
- Measured cost (tiny run, ETTh1, d_model=32, bs=32, pred_len=24, inference_steps=3):
  1 epoch = 267 steps in ~187 s ≈ 0.70 s/iter. GPU mem ~5.3 GB.
- The bottleneck is per-batch BERT text encoding + VAE + diffusion. NOTE: prompts are
  per-window (per-sample stats), so text embeddings are NOT cacheable across the dataset
  without changing the science (this is also why there is no prompt leakage, R1.4).
- Full-size config (d_model 128, real epochs 10) will be ~3-6x the tiny per-epoch cost.
  Rough per-run estimate at full size, 10 epochs, one dataset/horizon: ~0.5-1.5 GPU-hours
  depending on dataset size (Traffic/ECL are largest).

## P0 — Method-defining (run FIRST; code repaired + author-confirmed)

| PID | Experiment | Answers | Est. cost |
|-----|-----------|---------|-----------|
| P0.1 | Verified full-path main run ETTh1+Weather (sanity that repaired code trains sensibly) | C1,C4,C5,R1.6,R1.7 | ~2-4 GPU-h |
| P0.2 | Objective ablation: prediction-only (confirm D0.5) vs (optional) joint, ETTh1+Weather | C4,R1.6,R3.8 | ~4-6 GPU-h |
| P0.3 | VAE control 4-way: frozen SD-VAE / trainable VAE / TS-AE / direct projection + recon err | C5,R1.2,R5.1,R7.5 | ~1-2 GPU-days |
| P0.4 | TC control: BERT / numeric-only-text / numeric-MLP / no-TC + zero-shot leakage audit | C3,C6,R1.3,R7.7,R4.8,R1.4 | ~1-2 GPU-days |

## P1 — Reviewer-driven core

| PID | Experiment | Answers | Est. cost |
|-----|-----------|---------|-----------|
| P1.1 | Main long-term tables, 5 seeds, mean±std, paired t-test, horizon-wise (6 datasets x 4 horizons) | R1.12,R5.3,R7.9 | ~6-10 GPU-days |
| P1.2 | Regenerate few-shot tables (fix impossible MAE/MSE, R7.8) 5%/10% | R7.8,C8 | ~2-4 GPU-days |
| P1.3 | View selection: 7 views, single vs combos, alt triplets + cost | R1.1,R4.2,R4.7,C2 | ~3-5 GPU-days |
| P1.4 | Gate diagnostics: gate distribution across datasets/horizons + view corruption/mask | R1.5,R4.6 | ~2 GPU-days |
| P1.5 | Probabilistic (predict_samples): CRPS/QICE + coverage-width + reliability + NLL + seeds; vs NsDiff + vendored baselines RERUN | R3.2,R3.3,R7.11,C10,R7.10 | ~4-6 GPU-days |
| P1.6 | Baseline fairness rerun: iTransformer/TimeMixer/TimeXer + VisionTS/VisionTS++ same split/horizon | R7.10,R5.2 | ~5-8 GPU-days |
| P1.7 | Efficiency profiling: total+trainable params, size, FLOPs, peak mem, train time, 1-sample & 100-sample latency | R7.13,C11 | ~1 GPU-day |
| P1.8 | Cross-dataset ablation (not just Weather) | R1.11,R7.14 | ~3-4 GPU-days |
| P1.9 | Input-length study (explain 512 vs 96) | R4.5 | ~1-2 GPU-days |

## P2 — If budget remains

| PID | Experiment | Answers | Est. cost |
|-----|-----------|---------|-----------|
| P2.1 | Robustness suite: missing/noise/outliers/irregular timestamps/true cross-domain | R7.12,C12 | ~3-5 GPU-days |
| P2.2 | Fusion taxonomy: early/inter/late/hybrid; add/concat/attn/gate | R4.3,R3.5 | ~3 GPU-days |
| P2.3 | TS foundation-model zero-shot refs (Chronos-2/Moirai via HF), clearly labeled | R5.2 | ~2-4 GPU-days |
| P2.4 | ViTime baseline (if weights reachable without Google Drive) | R5.2,R7.12 | ~2 GPU-days |

## Adopted baselines (from TECH_SCOUTING.md)

Point: iTransformer, TimeMixer(++), TimeXer, VisionTS, VisionTS++ (+ existing legacy set).
Probabilistic: NsDiff (RERUN, metric-orientation caveat), + rerun vendored CSDI/TimeGrad/
TMDM/DiffusionTS/TimeDiff. Zero-shot refs: Chronos-2/Moirai (labeled, P2).

## Rough total

- P0: ~3-5 GPU-days. P1: ~27-42 GPU-days. P2: ~10-16 GPU-days.
- On 2 GPUs in parallel, P0+P1 ≈ 15-24 wall-clock days — feasible before 2026-09-25 IF started
  soon and P2 is treated as optional. Traffic/ECL are the expensive datasets.

## Immediate cheap step (no budget approval needed, running now)

- Ablation smoke matrix (full/without_TC/FC/VE/TE/ldm, 1 epoch, tiny) to confirm routing +
  sensible relative behavior on GPU 1. Results -> ABLATION_SMOKE_RESULTS.md.

## Open questions for author (budget confirmation)

1. Approve this P0->P1 queue and the ~15-24 wall-clock-day estimate on 2 GPUs?
2. Which P2 items (robustness / fusion taxonomy / foundation-model zero-shot / ViTime) are in scope?
3. Seed count for main tables: 5 (recommended) vs 3 (cheaper)?
4. Confirm HF dataset mirror acceptable, or provide original snapshot via reachable channel.
