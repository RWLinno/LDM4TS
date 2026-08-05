# P0_RESULTS.md

Phase 5 P0 results (git-tracked summary; full evidence in experiments_runner/runs/<id>/).
Config: d_model=128, d_ldm=256, e_layers=2, 10 epochs, bs=32, inference_steps=20, seed=1,
repaired code (IF branch). VAE frozen SD-VAE, TC=BERT unless noted.

## P0.1 full-path main run (ETTh1 + Weather, 4 horizons) — COMPLETE (8/8)

| dataset | pred_len | MSE | MAE | trainable | total params |
|---------|----------|-----|-----|-----------|--------------|
| ETTh1 | 96 | 0.3889 | 0.4106 | 7.50M | 200.6M |
| ETTh1 | 192 | 0.4415 | 0.4384 | 7.57M | 200.7M |
| ETTh1 | 336 | 0.5008 | 0.4694 | 7.69M | 200.8M |
| ETTh1 | 720 | 0.5679 | 0.5075 | 7.99M | 201.1M |
| Weather | 96 | 0.1657 | 0.2156 | 11.48M | 204.6M |
| Weather | 192 | 0.2152 | 0.2554 | 11.56M | 204.7M |
| Weather | 336 | 0.2718 | 0.2972 | 11.67M | 204.8M |
| Weather | 720 | 0.3493 | 0.3473 | 11.98M | 205.1M |

- All satisfy MAE <= sqrt(MSE). Losses converged with early stopping.
- Results are in a sensible, competitive range for these datasets (sanity PASS): the repaired
  full model (TC+FC active, trainable denoiser, prediction-MSE objective) trains coherently.
- IMPORTANT for R7.13: trainable params ~7.5-12M but TOTAL ~200-205M (frozen BERT+SD-VAE).
  Confirms the manuscript's "6.7M" must be reported as trainable-only with total stated.
- These are seed-1 single runs; the headline tables use 3 seeds (P1.1).

## P0.3 VAE 4-way control — RERUNNING (had a checkpoint-collision bug, now fixed)

First run was invalidated: variants shared model_id -> checkpoint path collision (fixed in
commit 3c38fad, unique model_id per variant). Rerunning frozen/trainable/ts_ae/direct on
ETTh1+Weather. Answers R1.2/R5.1/R7.5. Results appended when complete.

## P0.4 TC 4-way control — QUEUED (after P0.3)

bert / numeric_text / numeric_mlp / none on ETTh1+Weather. Answers R1.3/R4.8/R7.7.
Prompts use observed window only (no leakage, R1.4). Results appended when complete.

## Note on bug caught

The P0.3/P0.4 checkpoint-collision was caught by cross-checking metrics (identical MSE across
supposedly different variants) + a state_dict-mismatch crash. Fixed before any contaminated
number entered a table. P0.1 and P1.1 were unaffected (unique per dataset/horizon/seed).
