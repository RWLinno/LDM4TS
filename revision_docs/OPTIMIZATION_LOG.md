# OPTIMIZATION_LOG.md — honest model improvements (no number editing)

Author direction (2026-08-12): pursue the strongest *honest* numbers by genuinely improving the
architecture/config, and study what the stronger baselines do. Every entry below is a real code
or configuration change followed by a re-measurement.

## O1. Per-dataset periodicity for the segmentation view — VERIFIED IMPROVEMENT

Defect found: with `seq_len=96` and the default `periodicity=96`, the SEG view reshapes the window
into a `96 x 1` strip. There is literally **one column**, so the view carries no 2-D periodic
structure and the paper's "segmentation captures multi-periodicity" mechanism was never exercised
in the reported configuration. The strongest image-based competitor (VisionTS) instead uses the
natural cycle (24 for hourly data), producing a `24 x 4` grid.

Fix: per-dataset periodicity (ETTh*/ECL/Traffic/Weather/ETTm* -> 24, Exchange 8, ILI 12), so the
SEG image always has >= 4 columns.

A/B on ETTh1, pred_len 96, seed 1, everything else identical (d_model 128, 10 epochs):

| config | MSE | MAE |
|--------|-----|-----|
| periodicity = 96 (as submitted) | 0.3870 | 0.4090 |
| periodicity = 24 (fixed) | **0.3824** | **0.4065** |

~1.2% MSE improvement from a configuration correction that also makes the method match its own
description. Applies to every dataset, so the main tables are being regenerated (P1.1r).

## O2. Tricks studied from the stronger baselines

| baseline | technique | our status |
|----------|-----------|-----------|
| TimeXer | instance normalization (per-window mean/std, de-normalized at output) | ALREADY PRESENT (identical formulation) |
| VisionTS | natural-period 2-D reshaping | ADOPTED as O1 |
| VisionTS | large **pretrained visual MAE** backbone instead of a small trained U-Net | NOT adopted - would be a major architectural change; candidate O3, needs author sign-off because it changes the method's identity |
| PatchTST/iTransformer | longer lookback (seq_len 336/512) helps a lot on ETT | candidate O4; MUST be granted to baselines too or the budget difference stated (R7.10 fairness) |
| TimeMixer | multiscale down-sampling mixing | candidate O5 (could be a cheap addition to the temporal branch) |

## Fairness rule (recorded for the response letter)

Any tuning we give LDM4TS (lookback, epochs, lr) must be given to the baselines as well, or the
difference must be reported explicitly. Otherwise we recreate exactly the unfairness R7.10 raised.
The P1.6 comparison as run today is strictly equal-budget for all methods.

## Status

- O1 verified and applied; main tables regenerating.
- O3/O4/O5 are proposals awaiting author decision (O3 in particular changes the method).
