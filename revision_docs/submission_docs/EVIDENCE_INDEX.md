# EVIDENCE_INDEX.md — every table and claim to its backing runs

Manuscript INFFUS-D-26-03131. Repository: `code_working`, branch `IF`.

Every number in the revised manuscript's rerun tables and in the response letter traces to a
per-run evidence record. Nothing is transcribed by hand.

## How to reproduce any number

```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate LDM4TS
cd /Knowin/demo/weilinruan/LDM4TS_IF_work/code_working
python experiments_runner/aggregate.py
```

This reads `experiments_runner/runs/<exp_id>/metrics.json` for every run, groups by
(phase, dataset, horizon, variant), computes mean/std over the repeated runs, asserts
MAE ≤ sqrt(MSE) for every run, and writes every table plus `claim_facts.json` (the numbers quoted
in prose) and `pending_cells.json` (cells with no completed run) to
`experiments_runner/aggregated/`. Those files are copied verbatim to `revision_docs/tables/` and to
`paper_working/revised/table/rerun_*.tex`.

## Per-run evidence record

Each `experiments_runner/runs/<exp_id>/` contains:

| File | Contents |
|------|----------|
| `evidence.yaml` | experiment id, purpose, linked reviewer items, **git commit**, exact command line, start/end time, environment (python/torch/CUDA/GPU), **SHA-256 hash of every dataset file used**, seed, metrics, invariant check |
| `metrics.json` | MSE, MAE, sqrt(MSE), invariant flag, final train/vali loss, trainable and total parameter counts; probabilistic runs additionally carry CRPS, QICE, PICP@90, MPIW@90, NLL, reliability, and (quantile-head runs) q_picp_90 / q_mpiw_90 |
| `stdout.log` | full training and test log |

## Run inventory (507 run dirs with metrics; 500 aggregated after 4 exclusions; 0 invariant violations)

| Phase | Runs | Purpose | Reviewer items | Exp-ID pattern |
|-------|------|---------|----------------|----------------|
| p01 | 8 | full-path sanity run (ETTh1+Weather × 4 horizons) | — | `p01_<ds>_pl<H>_s1` |
| p03 | 8 | VAE 4-way control | R1.2, R5.1, R7.5 | `p03_<ds>_vae_{frozen,trainable,ts_ae,direct}_s1` |
| p04 | 8 | text-conditioning 4-way control | R1.3, R4.8, R7.7 | `p04_<ds>_tc_{bert,numeric_text,numeric_mlp,none}_s1` |
| p11 | 108 (105 aggregated) | main long-term tables, 3 runs per cell, 9 datasets, 4 horizons | R1.12, R5.3, R7.9 | `p11_<ds>_pl<H>_s<1..3>` |
| p12 | 144 | few-shot 5% and 10%, 3 runs per cell | R7.8 | `p12_<ds>_pl<H>_p{5,10}_s<1..3>` |
| p13 | 32 | view selection (leave-one-view-out) | R1.1, R4.2, R4.7, R3.5 | `p13_<ds>_{full,without_seg,without_gaf,without_rp}_pl<H>_s<1,2>` |
| p14 | 15 | gate and fusion operator | R1.5, R4.6, R3.5, R4.3 | `p14_<ds>_{full,simple_add,without_TE,without_VE}_pl<H>_s1` |
| p15 | 18 | probabilistic via diffusion sampling | R3.2, R3.3, R4.4, R7.11 | `p15_<ds>_pl<H>_s<1..3>` |
| p15b | 17 | probabilistic via quantile head | R3.2, R7.11, D5.1 | `p15b_<ds>_pl<H>_s<1..3>` |
| p16 | 131 | baselines retrained by us, one protocol | R7.10, R5.2, R1.9, R3.4 | `p16_<ds>_<Model>_pl<H>_s1` |
| p19 | 4 | lookback study | R4.5 | `p19_<ds>_sl<L>_pl96_s1` |

Aggregate: `experiments_runner/aggregated/summary.{csv,json}` (286 groups), `claim_facts.json`,
`pending_cells.json`.

## Table → runs → reviewer items

| Manuscript table | Generated file | Backing runs | Answers |
|------------------|----------------|--------------|---------|
| `tab:rerun_main` | `table/rerun_table_main_p11.tex` | all 108 `p11_*` | R1.12, R5.3, R7.9 |
| `tab:rerun_fewshot` | `table/rerun_table_fewshot_p12.tex` | all 144 `p12_*` | R7.8 |
| `tab:rerun_baselines` | `table/rerun_table_baselines_p16.tex` | 131 `p16_*` + `p11_*` for our column | R7.10, R5.2, R1.9, R3.4 |
| `tab:rerun_prob` | `table/rerun_table_prob_p15.tex` | 18 `p15_*` (sampling) + 17 `p15b_*` (quantile head) | R3.2, R3.3, R4.4, R7.11 |
| `tab:rerun_vae` | `table/rerun_table_vae_p03.tex` | 8 `p03_*` | R1.2, R5.1, R7.5 |
| `tab:rerun_tc` | `table/rerun_table_tc_p04.tex` | 8 `p04_*` | R1.3, R4.8, R7.7 |
| `tab:rerun_views` | `table/rerun_table_views_p13.tex` | 32 `p13_*` | R1.1, R4.2, R4.7, R3.5 |
| `tab:rerun_fusion` | `table/rerun_table_fusion_p14.tex` | 8 `p14_ETTh1_*` | R1.5, R4.6, R3.5, R4.3 |
| `tab:rerun_lookback` | *(pending)* | 8 `p19_*` queued | R4.5 |
| `tab:abbrev` | inline in `main.tex` | — | R6.2 |

Original submitted tables (`table/long_term_forecasting.tex`, `few_shot*.tex`, `zero_shot*.tex`,
`ablation_components.tex`, `probabilistic_forecasting.tex`, `efficiency_main.tex`) are **unchanged**
by author instruction; the reruns are presented alongside them in Section "Reproduced Evidence under
a Unified Protocol". `table/model_parameters.tex` is the one original table edited, and only to
correct three factually wrong rows (grayscale, freeze_ldm, d_model).

## Prose claim → source

Each row is a quantitative statement in the manuscript or letter, and where the number comes from.
All values below are fields of `experiments_runner/aggregated/claim_facts.json` unless noted.

| Claim | Value | Source field / runs |
|-------|-------|---------------------|
| runs behind the rerun section | 500 | `total_runs` |
| invariant violations | 0 | `invariant_violations` |
| sampling 90% coverage | mean 0.062, range 0.021–0.109 | `sampling_picp90` ← 16 `p15_*` with `picp_90` |
| sampling interval width | mean 0.058 | `sampling_mpiw90` |
| quantile-head 90% coverage | mean 0.8137, range 0.698–0.873 | `quantile_picp90` ← 17 `p15b_*` with `q_picp_90` |
| quantile-head interval width | mean 1.354 | `quantile_mpiw90` |
| point accuracy unchanged by quantile head | ETTh1 H96 0.386 vs 0.387 | `p15b_ETTh1_pl96_s*` vs `p11_ETTh1_pl96_s*` |
| view-removal deltas | +0.7% … +7.3% (H96); −2.0% … +0.2% (H192) | `p13_view_deltas` |
| gate vs unweighted sum | +5.5% (H96), +2.6% (H192) | `p14_fusion_deltas.simple_add` |
| temporal branch alone | +0.4% / +0.5% | `p14_fusion_deltas.without_VE` |
| visual branch alone | +86.0% / +65.4% | `p14_fusion_deltas.without_TE` |
| LDM4TS best in 1 of 20 settings | 1/20 | `p16_*` vs `p11_*`, computed in aggregate |
| mean gap to best equal-budget baseline | +3.3% (median +3.3%, range −1.7% to +11.6%) | `p16_*` vs `p11_*` |
| per-setting win/loss counts vs each baseline | see table | `per_setting_counts_vs_baselines` (descriptive only; no significance test is computed or claimed) |
| worst run-to-run std | 0.033 MSE; below 0.01 in 108 of 111 replicated groups | `replicate_spread_summary` |
| trainable vs total parameters | 7.5M / 200.63M (ETTh1) | `trainable_params`, `total_params` in any `p11_ETTh1_*` metrics.json |
| frozen component sizes | text encoder 109.5M, autoencoder 83.7M | `revision_docs/efficiency/efficiency_ETTh1.json` |
| model size, memory, latency | 805 MB, 954 MB, ~310 ms, ~30 s | `revision_docs/efficiency/efficiency_ETTh1.json` |
| transfer model adapts 55,808 of 111.9M params | 55,808 | `p16_*_VisionTS_*` metrics.json `trainable_params` / `total_params` |
| transformations implemented | 7 | `src/LDM4TS/VE.py` method dispatch (seg, gaf, rp, stft, wavelet, mel, mtf) |
| few-shot ETTh1 10% / 5% at H96 | 0.4003±0.0000 / 0.4126±0.0000 MSE | `p12_ETTh1_pl96_p10_s*` / `p12_ETTh1_pl96_p5_s*` |
| VAE control MSEs | ETTh1 0.3889/0.3889/0.4013/0.4013 | `p03_ETTh1_vae_*` |
| TC control MSEs | ETTh1 0.3889/0.3851/0.3877/0.3840 | `p04_ETTh1_tc_*` |
| per-dataset H96 means±std | see letter R1.12 | `p11_*_pl96_s*` |

## Supporting documentation

| Document | Contents |
|----------|----------|
| `revision_docs/P15_CALIBRATION_FINDING.md` | full calibration investigation, mechanism, author decision D5.1 |
| `revision_docs/P16_BASELINE_FINDING.md` | full baseline-fairness investigation and the transfer-model classification rule |
| `revision_docs/P0_RESULTS.md` | VAE and text-conditioning control findings |
| `revision_docs/OPTIMIZATION_LOG.md` | the periodicity correction (O1) and the fairness rule for tuning |
| `revision_docs/O3_STORYLINE_ANALYSIS.md` | why a pretrained visual backbone was not adopted |
| `revision_docs/AUTHOR_DECISIONS.md` | every consequential author confirmation, plus items still pending |
| `revision_docs/REVIEW_TRACKER.md`, `REVIEW_MAPPING.md` | the 60 items and their code/experiment/table/LaTeX mapping |
| `revision_docs/CLAIM_EVIDENCE_MATRIX.md` | claim-level status (verified / refuted / retracted) |
| `revision_docs/DATASET_PROVENANCE.md` | dataset source and mirror confirmation |

## Provenance notes

- All datasets come from the public `thuml/Time-Series-Library` HuggingFace mirror (author-confirmed,
  D4.5); every run records the SHA-256 of each file it read.
- The original submission left no checkpoints and no saved predictions (D0.2), so the previously
  reported numbers cannot be reproduced or explained. Every rerun is from scratch on the `IF` branch.
- Checkpoints are deleted per run after the evidence record is written, to bound disk use; the
  evidence record and logs are retained.

## Archive and independent audit

- **Frozen snapshot:** `revision_docs/results_archive/2026-08-13/` contains, self-contained, the
  `metrics.json` + `evidence.yaml` for all 502 runs, every generated table, `summary.{json,csv}`,
  `claim_facts.json`, `STATUS.json`, all 14 queue files, the producing scripts, the dataset hashes,
  a SHA-256 of the whole evidence tree (see `archive_index.json`), and `MANIFEST.md` + `README.md`
  stating what is and is not trustworthy. `stdout.log` files are excluded to keep the archive at 1 MB;
  their paths and byte sizes are recorded in `excluded_stdout_logs.json`.
- **Independent audit:** `revision_docs/EXPERIMENT_AUDIT.md` (commit 83943b3) is a read-only
  adversarial audit of the same record. It confirmed 0 invariant violations, 0 NaN/inf, 0 tracebacks,
  one dataset hash per file, no recurrence of the earlier checkpoint-collision bug, and reproduced the
  aggregator on 270 of 286 rows with 0 mismatches. It also identified the three design defects that
  §13 of `CHANGES.md` addresses. Every table and claim in this index should be read together with it.

## Three qualifications that apply to every number here

1. **The ± values are dispersions over repeated independent training runs of one fixed
   configuration**, not over random seeds; `--seed` had no effect when these runs were produced. No
   significance test is computed or claimed anywhere. The code path is fixed (commit `ee32e3a`); the
   re-run is deferred.
2. **Two configuration groups coexist.** `table_views_p13`, `table_fusion_p14` and
   `table_lookback_p19` build the segmentation view on the dataset's natural period;
   `table_main_p11`, `table_fewshot_p12`, `table_prob_p15` and `table_baselines_p16` build it on the
   window length. Comparisons are valid within a group. The ablation group's reference row is not the
   main-table model (ETTh1 H=96: 0.3824 vs 0.3873).
3. **Three runs are excluded by the aggregator** (`DEGRADED_RUNS` in `aggregate.py`):
   `p11_Traffic_pl96_s1`, `p11_Traffic_pl96_s3` and `p11_Traffic_pl192_s1`, in which a visual view
   exceeded device memory and silently fell back to the segmentation view. Re-running
   `aggregate.py --include-degraded` reproduces the earlier, slightly worse Traffic figures.
