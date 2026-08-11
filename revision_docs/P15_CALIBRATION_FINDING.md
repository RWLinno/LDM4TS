# P15_CALIBRATION_FINDING.md — the probabilistic claim does NOT hold

Date: 2026-08-11. Phase 5 / P1.5. Reviewers: R3.2, R3.3, R4.4, R7.11. Claim: C10.

## What we measured

15 completed probabilistic runs (ETTh1/ETTh2/ETTm2, pred_len 96/192, 3 seeds, S=100 samples
drawn by stochastic reverse diffusion), evaluated with CRPS, QICE, and the calibration
diagnostics we added (PICP@90, MPIW@90, Gaussian NLL, reliability).

| run | MSE | MAE | CRPS | QICE | PICP90 | MPIW90 | NLL |
|-----|-----|-----|------|------|--------|--------|-----|
| ETTh1 pl192 (3 seeds) | 0.450 | 0.443 | 0.051 | 0.164 | 0.057 | 0.069 | ~1.06e3 |
| ETTh1 pl96 (2 seeds) | 0.384 | 0.407 | 0.014 | 0.175 | 0.021 | 0.022 | ~2.68e4 |
| ETTh2 pl96 (3 seeds) | ~0.297 | ~0.350 | 0.047 | 0.156 | ~0.107 | ~0.090 | ~1.2e4 |
| ETTh2 pl192 (2 seeds) | ~0.378 | ~0.405 | 0.053 | 0.161 | ~0.075 | ~0.084 | ~1.1e4 |
| ETTm2 pl96 (2 seeds) | ~0.183 | ~0.266 | 0.022 | 0.166 | ~0.054 | ~0.038 | >1e6 |
| ETTm2 pl192 (3 seeds) | ~0.250 | ~0.312 | 0.032 | 0.166 | ~0.053 | ~0.046 | ~2.4e5 |

Aggregate: **mean PICP@90 = 0.063** against a nominal 0.90, mean MPIW@90 = 0.060 while the
typical absolute error is ~0.365. The 90% intervals are roughly **6x too narrow** and cover
~6% of observations instead of 90%. NLL is enormous (1e3-1e6) precisely because the predictive
variance collapses toward zero while errors do not.

## Why (mechanism, verified in code)

The stochasticity used for "probabilistic forecasting" enters ONLY through the visual branch
(re-noising the latent and sampling the reverse-diffusion trajectory). That branch is then
blended by the gate with a **deterministic** temporal projection, and the model is trained with a
pure point MSE objective (D0.5) that actively suppresses output variance. The result is an
almost deterministic predictor with a vestigial spread: sample-to-sample variation is tiny
compared with the actual error.

Note the important nuance: **CRPS and QICE look "fine"** (CRPS 0.014-0.063, QICE ~0.16) even
though coverage is catastrophic. CRPS rewards sharp predictions and, computed this way, is
dominated by the point error; QICE as implemented compares bin occupancy of the *sample*
quantiles and is insensitive to a globally collapsed scale. This is exactly why R7.11 asked for
coverage/reliability/NLL in addition to CRPS/QICE — and why the original manuscript's
CRPS/QICE-only evidence created a false impression of calibration.

## Consequence for the manuscript (claim-level)

- Claim C10 ("calibrated forecasting", "well-calibrated prediction intervals") is **NOT
  supported** and must be retracted or restated. We cannot keep "calibrated" in the title,
  abstract, or contributions.
- R4.4's observation that CRPS and QICE tell inconsistent stories is confirmed and explained.
- Options (author decision required):
  (A) HONEST DOWNGRADE (recommended): remove all calibration claims; present the diffusion
      sampler as a *deterministic-by-design* feature extractor; report this negative result
      explicitly as a limitation and as an answer to R3.2/R3.3/R7.11. Cheapest, most defensible.
  (B) FIX THE MODEL: add an explicit probabilistic objective (quantile/CRPS/NLL head or a
      variance head) so intervals are learned, then re-run the probabilistic suite. Scientifically
      stronger, but it changes the method and needs new experiments.
  (C) Both: downgrade the claim now, and add (B) as a clearly-labeled extension if time permits.

## Status

- Diagnostics implemented and validated (calibrated synthetic data -> PICP90 0.894, reliability
  ~nominal), so the measurement itself is trustworthy.
- Evidence: experiments_runner/runs/p15_*/{metrics.json,evidence.yaml}; utils/metrics.py.
- Awaiting author decision before rewriting the probabilistic section and the abstract/title.
