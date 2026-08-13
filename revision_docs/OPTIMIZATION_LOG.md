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

## O6. Seed plumbing fixed (audit A1/A10) — CODE FIXED, RE-RUN DEFERRED

The independent audit (`EXPERIMENT_AUDIT.md`, A1) found that `--seed` had no effect:
`run_ldm.py:19-22` hard-coded `fix_seed = 2024` and seeded `random`/`numpy`/`torch` with that
constant, while `args.seed` reached only `utils/augmentation.py`, which is inactive because all
508 runs left `--augmentation_ratio` at 0. Every "3-seed" cell is therefore three runs of one
identical configuration, and the observed spread is GPU/cuDNN non-determinism.

**Fix applied (commit `ee32e3a`), author-approved option A:**

- `run_ldm.py`: new `set_seed(seed, deterministic=False)` seeds `random`, `numpy`, `torch`,
  `torch.cuda.manual_seed`, `torch.cuda.manual_seed_all`, and `PYTHONHASHSEED`. It is called
  immediately after `parse_args()`, before any model or dataloader is constructed, so the seed
  reaches initialisation and shuffling.
- New `--deterministic` flag: sets `cudnn.deterministic=True`, `cudnn.benchmark=False`,
  `CUBLAS_WORKSPACE_CONFIG=:4096:8` and `torch.use_deterministic_algorithms(warn_only=True)`.
  The `use_amp` branch no longer re-enables `cudnn.benchmark` when this flag is set.
- `LDM4TS_PE.py` (A10): the probabilistic sampler's `base_seed` is now `args.seed` instead of a
  hard-coded 42, and `sample()` no longer re-seeds from a global `randint` draw, which had
  discarded the caller's per-sample seed.

**Verified without touching a GPU** (`CUDA_VISIBLE_DEVICES=""`): the same seed reproduces
identical draws from all three RNGs, and seeds 1/2/3 diverge. Example first `torch.randn` draw:
seed 1 → 0.66135, seed 2 → 0.39230, seed 3 → 0.80328.

**DEFERRED, deliberately: the multi-seed re-run was NOT launched.** The author has no time before
the deadline. Cost if it is authorised later: p11+p12 alone is 252 runs ≈ 137 GPU-hours ≈ 23 h
wall-clock at 6 slots (audit §4). Until then the existing replicates are described in the paper
and the letter as **"three independent training runs"** and their spread as **run-to-run
variability**, never as seed variance, and no paired significance test is claimed. The fix means a
future re-run will produce genuine seed variation with no further code work.

## Status

- O1 verified and applied to p13/p14/p19 only; p01/p11/p12/p15/p15b/p16 ran with the default
  periodicity (audit A2). Consequence for the write-up: the ablation/lookback studies are reported
  as their own study with their own configuration note, and the main/baseline comparison is kept
  self-consistent on the un-corrected configuration. The p13/p14 `full` row is NOT presented as the
  main-table model. Note the correction moves our own main-table numbers in the favourable
  direction (−1.25% MSE on ETTh1 pl96, −2.00% on Weather pl96), so leaving it unapplied there is
  the conservative choice.
- O6 (seed plumbing) fixed in code; re-run deferred.
- O3/O4/O5 are proposals awaiting author decision (O3 in particular changes the method).
