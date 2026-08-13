# MANIFEST — experimental record snapshot, 2026-08-13 (UTC)

Self-contained snapshot of the LDM4TS revision experiments for manuscript INFFUS-D-26-03131.
Created by `experiments_runner/make_archive.py`, which only reads from the live runner.

## Provenance

| Field | Value |
|-------|-------|
| Git commit at archive time | `ee32e3a652c627d5d0cf78bec163a64b531058e5` |
| Branch | `IF` |
| Archive date (UTC) | 2026-08-13 |
| Run directories | 508 |
| `metrics.json` copied | 507 |
| `evidence.yaml` copied | 507 |
| `stdout.log` excluded | 508 files, 4.2 MB — paths and sizes recorded in `excluded_stdout_logs.json` |
| SHA-256 of the archived evidence tree | `abee96bfaf346965...` (recomputed at each archive refresh; full value in `archive_index.json`) |
| Distinct code commits across runs | see `archive_index.json` (per-run commit is in each `evidence.yaml`; see caveat A5) |
| Invariant violations (MAE ≤ sqrt(MSE)) | **0** |

## Contents

```
2026-08-13/
├── MANIFEST.md                  this file
├── README.md                    what is and is not trustworthy — read before using any number
├── archive_index.json           machine-readable index of everything below
├── excluded_stdout_logs.json    path + byte size of every stdout.log NOT copied
├── STATUS.json                  live scheduler state at archive time
├── aggregated/                  summary.{json,csv}, claim_facts.json, pending_cells.json,
│                                and all 8 generated *.tex tables
├── runs/<exp_id>/               metrics.json + evidence.yaml for all 502 runs with metrics
├── queues/                      all 14 queue_*.jsonl files
└── code/                        aggregate.py, run_experiment.py, scheduler.py, gen_queue.py,
                                 run_ldm.py — the scripts that produced and consumed the numbers
```

## Run counts per phase (runs with usable MSE/MAE)

| Phase | With metrics | Design | Purpose | Reviewer items |
|-------|--------------|--------|---------|----------------|
| p01 | 8 | 2 ds × 4 pl × 1 | full-path sanity | — |
| p03 | 8 | 2 ds × 4 VAE modes | autoencoder control | R1.2, R5.1, R7.5 |
| p04 | 8 | 2 ds × 4 TC modes | text-conditioning control | R1.3, R4.8, R7.7 |
| p11 | 108 | 9 ds × 4 pl × 3 | main long-term tables | R1.12, R5.3, R7.9 |
| p12 | 144 | 6 ds × 4 pl × 2 pct × 3 | few-shot 5% / 10% | R7.8 |
| p13 | 32 | 2 ds × 4 view sets × 2 pl × 2 | view selection | R1.1, R4.2, R4.7, R3.5 |
| p14 | 16 | 2 ds × 4 operators × 2 pl × 1 | gate / fusion operator | R1.5, R4.6, R3.5, R4.3 |
| p15 | 16 of 18 | 3 ds × 2 pl × 3 | probabilistic via sampling | R3.2, R3.3, R4.4, R7.11 |
| p15b | **18/18** | 3 ds × 2 pl × 3 | probabilistic via quantile head | R3.2, R7.11 |
| p16 | 138 of 140 | 5 ds × 7 models × 4 pl × 1 | baselines retrained by us | R7.10, R5.2, R1.9, R3.4 |
| p19 | 8 | 2 ds × 4 lookbacks × 1 | lookback study | R4.5 |
| **Total** | **505 usable** (507 metrics.json, 2 partial) | | | |

Incomplete at archive time: only **two** cells, both still training --
`p16_ETTm1_TimesNet_pl720_s1` and `p16_Weather_VisionTS_pl96_s1`. Both print as `--` in the tables and
are excluded from every quoted count. The six previously orphaned cells (audit A3) have all been run,
so that caveat no longer applies. Two `p15_*` cells (`p15_ETTh1_pl96_s3`, `p15_ETTh2_pl192_s1`) hold a
partial `metrics.json` with no MSE and are correctly excluded by the aggregator.

## Dataset hashes

Each file has exactly **one** SHA-256 across all 502 runs — no silent data swap. Source: the
public `thuml/Time-Series-Library` HuggingFace mirror (author-confirmed, D4.5).

| File | SHA-256 (first 16) |
|------|--------------------|
| `dataset/ETT-small/ETTh1.csv` | `f18de3ad269cef59` |
| `dataset/ETT-small/ETTh2.csv` | `a3dc2c597b9218c7` |
| `dataset/ETT-small/ETTm1.csv` | `6ce1759b1a18e332` |
| `dataset/ETT-small/ETTm2.csv` | `db973ca252c6410a` |
| `dataset/electricity/electricity.csv` | `7e45845d54c5219b` |
| `dataset/exchange_rate/exchange_rate.csv` | `48b4d9d3d508f510` |
| `dataset/illness/national_illness.csv` | `93601f64d2566dc7` |
| `dataset/traffic/traffic.csv` | `cb06463d56fa17d8` |
| `dataset/weather/weather.csv` | `34ee981d07313e51` |

Full values are in `archive_index.json` and in every per-run `evidence.yaml`.

## Known caveats (from `revision_docs/EXPERIMENT_AUDIT.md`, commit 83943b3)

These are properties of the *design*, not errors in the recorded numbers. See `README.md` in this
directory for what each one means for use of the data.

| ID | Severity | Caveat |
|----|----------|--------|
| A1 | critical | `--seed` had no effect at the time these runs were produced (`run_ldm.py` hard-coded `fix_seed=2024`; `args.seed` reached only the inactive augmentation path). All 112 multi-seed cells are **repeated runs of one identical configuration**; their spread is GPU/cuDNN non-determinism, not seed variance. Fixed in code at commit `ee32e3a`, **after** these runs; no re-run has been performed. |
| A2 | critical | The O1 periodicity correction (`--periodicity 24`) reached only p13/p14/p19. p01/p11/p12/p15/p15b/p16 ran with the default 96. The ablation `full` row is therefore not the main-table model (ETTh1 pl96: 0.3824 vs 0.3873). |
| A3 | ~~high~~ **RESOLVED** | The previously orphaned cells were queued and run; only two cells remain incomplete and both were actively training at archive time. This caveat no longer applies. |
| A4 | high (**now enforced in code**) | Three Traffic runs silently degraded: GAF/RP construction hit CUDA OOM and fell back to the segmentation view, so they are effectively view-ablated runs. `p11_Traffic_pl192_s1` (1093 fallbacks), `p11_Traffic_pl96_s1` (106), `p11_Traffic_pl96_s3` (106). pl336/pl720 are clean. |
| A5 | high | 26 distinct code commits across 502 runs; 12 multi-run cells mix commits, and for p11 ETTh1 an intervening commit changed the SEG view's min-max normalisation from global to per-sample/per-channel. Per-run commit hashes are preserved in `evidence.yaml`. |
| A6 | high | p13 view effects: only 5 of 12 comparisons resolve above the run-to-run noise, and 3 favour removal. Do not read the percentages as established per-view effects. |
| A7 | high | Quantile-head coverage is **mean 0.8137, range 0.698–0.873** across all 18 runs against a 0.90 nominal — not the "0.81–0.87" some earlier documents state. `p15b_ETTh2_pl192_*` reaches only 0.698. |
| A8 | medium | `p16_ETTh1_TimesNet_pl720_s1` diverged (train loss falls, vali/test climb); its reported MSE 0.9974 reflects a validation-selection failure, not the method's capability (epoch-1 test loss was 0.5459). |
| A9 | medium | 9 of 189 adjacent-horizon pairs are non-monotonic; the two largest are ETTh1 few-shot pl336, which never converged. |
| A10 | medium | The probabilistic sampler also hard-coded its seeds (`base_seed = 42`), so p15 sample spread was not controlled by `--seed` either. Fixed at `ee32e3a`, after these runs. |
| A11 | medium | 35 `summary.csv` rows report `mse_std = 0.0` with n > 1 — faithful to the data, and a direct consequence of A1. |
| A12 | medium | Ablation depth: p14 and p19 are single-run per cell, p13 is two runs per cell. All three studies are now **complete** (16/16, 8/8, 32/32), so the limitation is replication depth, not coverage. |
| A13 | low | p01 duplicates 8 p11 configurations exactly (same command, same checkpoint path). Useful as a non-determinism noise floor; **not** independent confirmation. |
| A14 | low | 5 run directories hold a partial `metrics.json` (losses/params, no MSE). `aggregate.py` correctly excludes them. |

## Reproducing every table from this archive

```bash
# from code_working, against the live runs/ tree
python experiments_runner/aggregate.py
# outputs land in experiments_runner/aggregated/ and match aggregated/ in this archive
```

The aggregator was independently re-derived during the audit: 270 of 286 `summary.csv` rows were
recomputed from `metrics.json` with **0** mismatches in mean or run count. The 16 unmatched rows are
p03/p04, where the CSV writes `pred_len=0` because those exp_ids carry no `pl` token (all are
genuinely pl96) — a labelling quirk, not a data error.
