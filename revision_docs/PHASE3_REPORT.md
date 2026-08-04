# PHASE3_REPORT.md — Code Repair + Smoke Tests

Reconstructed 2026-08-04 (git-tracked). Branch IF. Each fix is its own commit.

## Fixes (commits on IF)

| # | Commit | What | Reviewer |
|---|--------|------|----------|
| 1 | ea0a9e0 | output_type read from config (was hardcoded 'without_TC') | R1.6/R1.7 |
| 2-4 | b7446bb | full=TC+FC coexist; drop dead diffusion aux-loss; VAE decode grad flows to trainable U-Net | R1.6/R3.8/R1.7/R7.6 |
| 5 | a547603 | iterative reverse diffusion at inference + stochastic flag | R7.11 |
| 6 | cd2dd56 | implement predict_samples (was missing) | R3.2/R7.11 |
| 7 | 8747a19 | remove unused 2nd BERT (~110M dead params) | R7.7/R7.13 |
| 8 | 4d39928 | fix ablation script args (--gate_dim->--d_fusion, without_VE) | R1.11/R7.14 |
| - | c0243d1 | smoke tests (8, all pass) | R7.8 |
| - | 83c42cd | add missing prompt_bank descriptions | R1.4 caution |

## Smoke tests (tests/test_smoke.py) — 8/8 pass

1. full forward returns tensor (not tuple). 2. all 10 output_type variants route + flag honored.
3. full passes both TC and FC. 4. prediction MSE backprops to trainable U-Net; VAE frozen.
5. predict_samples shapes [B,pred_len,D,S]+mean, variance>0. 6. deterministic seed.
7. NO target leakage (output invariant to dec_inp). 8. MAE<=sqrt(MSE) invariant (R7.8).

## Tiny end-to-end run (real ETTh1, GPU 1) — PASS

1 epoch/267 steps/~0.70 s-iter, train loss 0.339; vali+earlystop+ckpt OK; test mse 0.7998,
mae 0.4430; invariant OK (MAE 0.443 <= sqrt(MSE) 0.894). Learnable 5.15M / total 198.3M
(confirms R7.13: 6.7M excludes frozen BERT+VAE). Execution-path validation only.

## Environment

conda LDM4TS (py3.9), torch 2.3.1+cu121, transformers 4.44.2, diffusers 0.32.1.
Datasets: HF thuml/Time-Series-Library. GPU: A800-80GB (GPU 1).

## Follow-ups

- prompt_bank descriptions are standard-knowledge placeholders; zero-shot leakage audit (R1.4)
  must confirm exact prompt scope. Prompts are per-window (per-sample stats), so no cross-dataset
  embedding caching (also = no leakage).
- auxiliary_weight removed; no checkpoints existed so no load-compat risk.

## DATA-LOSS INCIDENT (2026-08-04)

An external process periodically wiped non-git-tracked working-tree files: model.py, .gitignore,
tests/test_smoke.py were deleted and RESTORED from git; most of the workspace docs/ (not in git)
were lost and reconstructed here. MITIGATION: all docs now live under code_working/revision_docs/
(git-tracked) and are committed frequently.
