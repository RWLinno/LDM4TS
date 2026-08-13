# README — what in this archive is trustworthy, and what is not

Snapshot date 2026-08-13 (UTC). Commit `ee32e3a`. Read this before quoting any number from here.
Full inventory in `MANIFEST.md`; full audit in `revision_docs/EXPERIMENT_AUDIT.md`.

## Trustworthy without qualification

- **Every recorded metric value.** 505 usable runs; 0 violations of MAE ≤ sqrt(MSE), 0 NaN or inf,
  0 zero or negative metrics, 0 tracebacks, 0 killed runs. `sqrt_mse` matches `sqrt(mse)` to 1e-6
  in every run. Nothing was hand-edited: every number in every table is produced by
  `aggregate.py` from these files.
- **The aggregation.** Independently recomputed during the audit: 270 of 286 summary rows checked,
  0 mismatches in mean or run count.
- **Data provenance.** Each of the 9 dataset files has exactly one SHA-256 across all 502 runs. No
  silent data change mid-campaign.
- **The equal-budget baseline protocol.** All 7 baselines received identical `d_model 128`,
  `e_layers 2`, 10 epochs, batch 32, the same data files, the same splits and the same metric code,
  with correct model-specific arguments (verified per baseline in the audit). One exception is
  flagged below (A8).
- **The two headline findings.** The calibration finding (`P15_CALIBRATION_FINDING.md`) and the
  baseline-fairness finding (`P16_BASELINE_FINDING.md`) both survived independent recomputation.
  The calibration numbers here are the audited ones: sampling PICP@90 mean **0.0619**, quantile
  head mean **0.8137** with per-cell range **0.698–0.873**, over all 18 quantile-head runs.
- **The absence of the checkpoint-collision bug.** 0 duplicate metric groups at 8 decimal places
  in p03, p04, p13, p14 — the bug class that previously contaminated results did not recur.

## Trustworthy only with the stated qualification

- **The ± values are NOT seed variance.** At the time these runs were produced, `--seed` had no
  effect: `run_ldm.py` seeded from a hard-coded constant, and `args.seed` reached only an inactive
  augmentation path. The three runs per cell are **three independent training runs of one identical
  configuration**, and their spread measures GPU/cuDNN non-determinism. This is why 35 rows show
  `mse_std = 0.0000`. Describe them as *run-to-run variability*, never as seed variance, and do not
  compute significance tests from them. (The code was fixed at commit `ee32e3a`, after these runs;
  no re-run has been done.)
- **Two families of runs use different configurations.** The periodicity correction reached only
  p13/p14/p19. The main tables (p11/p12), the probabilistic study (p15/p15b) and the whole baseline
  comparison (p16) ran with the default periodicity. So the ablation/lookback `full` row is **not**
  the main-table model: on ETTh1 pl96 the same nominal config gives 0.3824 (ablation) versus 0.3873
  (main table). Use the ablation studies as an internally consistent study of their own and the
  main/baseline comparison as an internally consistent study of its own; do not mix a number from
  one into a sentence about the other.
- **Four runs are excluded by the aggregator, and the exclusions are enforced in code.** Three are
  ours: in `p11_Traffic_pl192_s1`, `p11_Traffic_pl96_s1` and `p11_Traffic_pl96_s3` the GAF and/or RP
  view hit CUDA OOM and silently fell back to the segmentation view, making them effectively
  view-ablated (Traffic pl336/pl720 are clean). One is a baseline: `p16_ETTh1_TimesNet_pl720_s1`
  diverged (train loss down, validation and test up monotonically), so its 0.997 reflects a
  validation-selection failure rather than TimesNet's capability. See `DEGRADED_RUNS` in
  `aggregate.py`; `--include-degraded` reproduces the unfiltered numbers.
- **View-ablation percentages are not established effects.** Only 5 of the 12 p13 comparisons
  resolve above the run-to-run noise, and in 3 of them removing a view helps. The supportable claim
  is that view contributions are dataset- and horizon-dependent, not that each view is necessary.
- **Lookback is dataset-dependent.** Longer lookback helps monotonically on Weather
  (0.1665 → 0.1480 at L=512, −11.1%) and hurts on ETTh1 (L=96 best at 0.3825). "512 is optimal" is
  not supported as a general claim.
- **Ablation depth is thin, though coverage is complete.** p13 (32/32), p14 (16/16) and p19 (8/8) all
  finished, but p14 and p19 are one run per cell and p13 is two, so small effects in those tables are
  not distinguishable from run-to-run variability. The effects the paper relies on are 2–86%.
- **p01 is not independent of p11.** The 8 p01 runs repeat 8 p11 configurations with the same
  command and the same checkpoint path. They are useful as a non-determinism noise floor and must
  not be counted as confirmation.
- **Commit heterogeneity.** 26 distinct code commits appear across the 502 runs, and 12 multi-run
  cells mix commits. For p11 ETTh1 the intervening change altered the SEG view's normalisation from
  global to per-sample/per-channel min-max — a semantic change. Per-run commit hashes are in each
  `evidence.yaml` and should be cited if a specific cell is contested.

## Not present in this archive

- **No zero-shot runs.** The manuscript's zero-shot table is from the original submission and has
  not been reproduced. This is the one remaining evidence gap (tracked as D6.1). It is now declared
  as such in the table caption, the surrounding prose and response-letter items R1.4 and R3.9, so it
  is a disclosed limitation rather than an implicit one.
- **No robustness / corruption / noise / missing-value runs.** R4.6 and R7.12 are answered by
  narrowing the claim, not by new experiments (D6.5).
- **No VAE reconstruction-error measurements.** p03 gives downstream MSE only; R1.2 and R7.5 also
  asked for reconstruction error.
- **No gate-weight distribution data.** Gate behaviour is evidenced indirectly, via the p14 branch
  isolation and operator comparison.
- **No `stdout.log` files** (4.2 MB total). They remain in the live tree; their paths and sizes are
  listed in `excluded_stdout_logs.json`, and they are the source for the OOM-fallback evidence
  behind A4 (`grep -c "Falling back" experiments_runner/runs/*/stdout.log`).
- **No checkpoints.** Deleted per run by design after each evidence record was written, to bound
  disk use.

## One-line summary

The recorded measurements are clean and reproducible. The design has three known limitations --
replicates are repeated runs rather than random seeds, two configurations coexist (the periodicity
correction reached only the ablation/lookback studies), and four runs are excluded for degradation or
divergence -- and every one is disclosed in the manuscript and enforced in the aggregation code rather
than worked around silently. The experimental matrix is otherwise complete: 505 usable runs, with two
baseline cells still training at archive time.
