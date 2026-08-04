# ABLATION_SMOKE_RESULTS.md

Cheap ablation smoke matrix (Phase 4). ETTh1, seq96/pred24, d_model=32, bs=32, 1 epoch,
inference_steps=3, GPU 1. Purpose: confirm output_type routing runs for every variant and
produces distinct, sensible behavior. NOT scientific results (1 epoch, shrunk model, no tuning).

| output_type | test MSE | test MAE | sqrt(MSE) | MAE<=sqrt(MSE) |
|-------------|----------|----------|-----------|----------------|
| full        | 0.7999   | 0.4431   | 0.8944    | OK |
| without_TC  | 0.5749   | 0.4016   | 0.7582    | OK |
| without_FC  | 0.6033   | 0.4114   | 0.7767    | OK |
| without_VE  | 0.3089   | 0.3589   | 0.5557    | OK |
| without_TE  | 0.7885   | 0.5707   | 0.8879    | OK |
| without_ldm | 0.3116   | 0.3606   | 0.5582    | OK |

## Interpretation (qualitative only)

- All 6 variants RUN and produce DISTINCT outputs -> output_type routing works (was previously
  dead; fixed in ea0a9e0). Confirms the repaired ablation switch.
- The MAE<=sqrt(MSE) invariant holds for every variant (relevant to R7.8).
- without_VE / without_ldm (temporal-only-ish paths) look best AT 1 EPOCH. This is EXPECTED:
  the visual/diffusion branch (VAE+U-Net+projection) needs far more than 1 epoch to become
  useful, while the temporal transformer converges faster. DO NOT read this as a scientific
  conclusion about component value - full-length multi-seed training (P0/P1) is required.
- full > without_TC/FC at 1 epoch likely reflects the larger optimization burden of the full
  conditioning path early in training, not a real ranking.

## Provenance

- Raw log: ablation_smoke_raw.log (this dir).
- Commit: repaired code at IF branch (ea0a9e0..83c42cd). Datasets: HF thuml mirror.
- Determinism: full result reproduced the earlier standalone tiny run (mse 0.7999 vs 0.7998),
  confirming reproducibility of the pipeline.
