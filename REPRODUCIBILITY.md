# REPRODUCIBILITY.md

How every number in the Information Fusion revision was produced, and how to reproduce it.

The rule this revision follows: **no number is hand-copied.** Each run writes its own metrics and
provenance, `aggregate.py` builds every table from those files, and `verify_claims.py` refuses to
pass if the prose disagrees with the tables. Read this together with the caveats in
[`README.md`](README.md#known-limitations-and-caveats).

## 1. Environment

Recorded from the live environment that produced the results:

| item | value |
|---|---|
| OS / driver | Linux, CUDA 12.1 runtime |
| GPU | NVIDIA A800-SXM4-80GB |
| Python | 3.9.25 |
| PyTorch | 2.3.1+cu121 |
| torchvision | 0.18.1+cu121 |
| numpy / pandas / scipy | 1.26.4 / 2.3.3 / 1.13.1 |
| transformers / diffusers / accelerate | 4.44.2 / 0.32.1 / 1.0.1 |
| timm | 1.0.27 |

```bash
conda env create -n LDM4TS -f revision_docs/conda_env_LDM4TS.yml
conda activate LDM4TS
# or, without conda:
pip install -r requirements.txt
```

- `revision_docs/conda_env_LDM4TS.yml` — full conda export (authoritative).
- `revision_docs/pip_freeze_LDM4TS.txt` — full `pip freeze` of the same environment.
- `requirements.txt` — pinned subset sufficient for the model, the runner and the tests.

Both records were regenerated against the live environment at the end of the revision, so they
include the packages added mid-revision for figure and document generation
(`python-pptx`, `PyMuPDF`, `pypdf`, plus `gdown`, `beautifulsoup4`, `lxml`, `soupsieve`,
`XlsxWriter`, `PySocks`). None of them affects a training result.

Each run re-records its own environment in `evidence.yaml`, so you can compare per run rather than
trusting these files globally.

## 2. Data

Datasets are **not** in the repository. Fetch them from the official HF mirror and place them at
the paths in [`README.md`](README.md#datasets):

```bash
python -c "from huggingface_hub import snapshot_download; \
snapshot_download(repo_id='thuml/Time-Series-Library', repo_type='dataset', local_dir='datasets_raw')"
```

Verify your copy against ours before comparing numbers — every run stores the SHA-256 of the CSV
it read:

```bash
sha256sum dataset/ETT-small/ETTh1.csv
grep -A2 file_hashes experiments_runner/runs/p11_ETTh1_pl96_s1/evidence.yaml
```

Across all 502 archived runs each dataset file has exactly one hash, i.e. no silent data swap
occurred during the revision.

## 3. The four-step pipeline

```bash
conda activate LDM4TS
cd code_working

# (1) QUEUE — one JSONL line per run: exp_id, purpose, reviewer items, seed, data file, argv
python experiments_runner/gen_queue.py <phase> [out.jsonl]
#     <phase> in: p01 p03 p04 p11 p12 p13 p14 p15 p15b p16 p19 p11s
#     default output: experiments_runner/queue_<phase>.jsonl

# (2) SCHEDULE — drains the queue across GPUs; idempotent and resumable
python experiments_runner/scheduler.py --queue experiments_runner/queue_<phase>.jsonl \
    --gpus 0,1 --slots_per_gpu 1
#     live board: experiments_runner/STATUS.json
#     a run whose evidence.yaml says "completion_status: completed" is skipped, so an
#     interrupted sweep can be restarted with the same command

# (3) AGGREGATE — rebuild every table from runs/*/metrics.json
python experiments_runner/aggregate.py                 # all phases
python experiments_runner/aggregate.py --phase p11     # one phase
python experiments_runner/aggregate.py --include-degraded   # keep the 4 excluded runs
#     writes experiments_runner/aggregated/{summary.csv,summary.json,claim_facts.json,table_*.tex}

# (4) VERIFY — the submission gate (exits non-zero on any mismatch)
python experiments_runner/verify_claims.py
```

Optional supporting steps:

```bash
python experiments_runner/vae_reconstruction.py --datasets ETTh1 Weather --device cpu
python experiments_runner/profile_efficiency.py --dataset ETTh1     # params / latency
python experiments_runner/make_archive.py                           # dated snapshot
bash   experiments_runner/verify_seeding.sh                         # A1 seed-plumbing gate
```

`verify_seeding.sh` is the cheap check that must pass before any multi-seed re-run: four tiny GPU
runs with seeds 1, 2, 1, 1 — different seeds must give a different epoch-1 train loss, the same seed
must reproduce.

## 4. Phase → queue → table mapping

| phase | queue | what it produces | table / artefact | reviewer items | runs |
|---|---|---|---|---|---|
| p01 | `queue_p01.jsonl` | sanity full-path run, 2 datasets × 4 horizons | none (noise floor only) | R1.6, R1.7, R7.2 | 8 |
| p03 | `queue_p03.jsonl` | VAE control: frozen / trainable / ts_ae / direct | `table_vae_p03.tex` | R1.2, R5.1, R7.5 | 8 |
| p04 | `queue_p04.jsonl` | text-conditioning control: none / bert / numeric_text | `table_tc_p04.tex` | R1.3, R4.8, R7.7 | 8 |
| p11 | `queue_p11.jsonl` | main table, 9 datasets × 4 horizons × 3 replicates | `table_main_p11.tex` | R1.12, R5.3, R7.9 | 105 |
| p12 | `queue_p12.jsonl` | few-shot 5% / 10%, 6 datasets × 4 horizons × 3 replicates | `table_fewshot_p12.tex` | R7.8 | 144 |
| p13 | `queue_p13.jsonl` | view ablation: full / without_{seg,gaf,rp} | `table_views_p13.tex` | R1.1, R4.2, R4.7 | 32 |
| p14 | `queue_p14.jsonl` | gate + fusion operator: full / without_{VE,TE} / simple_add | `table_fusion_p14.tex` | R1.5, R3.5, R4.3, R4.6 | 16 |
| p15 | `queue_p15.jsonl` | probabilistic via diffusion sampling (CRPS/QICE/PICP/MPIW/NLL) | `table_prob_p15.tex` | R3.2, R3.3, R7.11 | 16 |
| p15b | `queue_p15b.jsonl` | probabilistic via the quantile head | `table_prob_p15.tex` | R3.2, R3.3, R7.11, R4.4 | 18 |
| p16 | `queue_p16.jsonl` | 7 baselines, same protocol, 5 datasets × 4 horizons | `table_baselines_p16.tex` | R7.10, R5.2, R1.9, R3.4 | 137 |
| p19 | `queue_p19.jsonl` | lookback study L ∈ {96, 192, 336, 512} | `table_lookback_p19.tex` | R4.5 | 8 |
| p11s | `queue_p11s.jsonl` | **pending** genuine multi-seed re-run of the main table | would replace `table_main_p11.tex` | R1.12, R5.3, R7.9 | 0 of 108 complete |
| — | — | VAE reconstruction error | `table_vae_recon.tex` | R1.2, R7.5 | script |
| — | — | parameter counts / latency | `revision_docs/efficiency/` | R7.13 | script |

500 runs are aggregated. `p11s` is generated and has been started but **no cell has completed** —
that is the pending multi-seed re-run described in caveat 1 of the README; nothing from it enters any
table. `queue_gap*.jsonl`, `queue_retry.jsonl`,
`queue_oom_retry.jsonl` and `queue_remaining.jsonl` are top-up queues for cells that failed or were
added later; they contain no new configurations.

`exp_id` grammar (this is what `aggregate.py` parses):

```
p11_<dataset>_pl<horizon>_s<replicate>              main table
p12_<dataset>_pl<horizon>_p<pct>_s<replicate>       few-shot, variant = data fraction
p13|p14_<dataset>_<variant>_pl<horizon>_s<rep>      ablations, variant = output_type
p16_<dataset>_<Model>_pl<horizon>_s<rep>            baselines, variant = model name
p19_<dataset>_sl<lookback>_pl<horizon>_s<rep>       lookback study
```

## 5. The metric invariant check

For any prediction/target pair, mean absolute error can never exceed root mean squared error:

\[ \mathrm{MAE} \le \sqrt{\mathrm{MSE}} \]

This is the cheapest possible detector of transposed, mis-scaled or fabricated metric pairs, and it
is the check reviewer item R7.8 effectively asked for — the original few-shot table violated it.
It is enforced in three places:

1. **Per run.** Each `metrics.json` stores `sqrt_mse` and a boolean `mae_le_sqrt_mse`.
2. **Per cell, at aggregation.** `aggregate.py` sets `invariant_ok` for every group and prints
   `invariant violations: N`; the count is written to `summary.json` and `claim_facts.json` as
   `invariant_violations`. It is currently **0**.
3. **In the test suite.** `tests/test_smoke.py::test_mae_le_sqrt_mse_invariant` checks the
   inequality on random arrays, so the checking code itself cannot silently invert.

Re-run the check standalone:

```bash
python experiments_runner/aggregate.py | grep invariant
python - <<'PY'
import json, glob
bad = []
for p in glob.glob("experiments_runner/runs/*/metrics.json"):
    d = json.load(open(p))
    if "mse" in d and "mae" in d and d["mae"] > d["mse"] ** 0.5 + 1e-9:
        bad.append(p)
print("violations:", len(bad))
PY
```

Alongside it, `aggregate.py` also reports NaN/inf metrics, zero metrics and `sqrt_mse`
inconsistencies; the audit re-derived all of these independently and found none.

## 6. The claim-verification gate

```bash
python experiments_runner/verify_claims.py     # exits 0 only if prose == tables
```

The gate reads `aggregated/claim_facts.json` (regenerated by `aggregate.py`, never edited by hand)
and asserts, against the manuscript sources in `../paper_working/revised/` and
`revision_docs/response_letter.tex`:

**Values that must appear** — sampling PICP@90 mean, quantile PICP@90 mean and its min/max, the
quantile-head run count, the total aggregated run count, the p14 gate and branch-removal deltas, the
p19 lookback deltas in both directions, the per-setting win/loss counts against each baseline, the
VAE reconstruction MSEs, and the trainable/total parameter counts.

**Phrasings that must NOT appear** — superseded coverage values, the earlier 17-run quantile mean,
stale run counts, any p-value or sign-test language, and (in the paper) "three seeds" / "3 seeds" /
"random seed" / "seed variance" / "multi-seed". The last group is what keeps caveat 1 honest: as long
as the replicates are not real seeds, the paper is mechanically prevented from calling them seeds.

Because it reads `../paper_working/revised/`, the gate only runs inside the full working tree; from a
bare clone of this repository it will report the paper files as missing. Every fact it checks is
still inspectable in `aggregated/claim_facts.json`.

Current state: all checks pass, `invariant_violations: 0`, 500 runs aggregated, 4 runs excluded as
degraded with the reason recorded in `excluded_degraded_runs`.

## 7. What a fresh reproduction will and will not match

**Will match.** Dataset hashes, splits, model and optimiser configuration, parameter counts, the
metric code, the aggregation arithmetic and every claim checked by the gate.

**Will not match bit-exactly.** Training is not run in deterministic cuDNN mode, so re-running an
identical command reproduces MSE only to roughly the run-to-run noise floor we measured: median
|ΔMSE| ≈ 2.2e-4, worst case ≈ 2.0e-3 on ETTh1 H96. Differences of that size carry no meaning.
`set_seed(seed, deterministic=True)` is available if you want stricter determinism, at a throughput
cost, but the archived runs were not produced that way.

**Cost.** Roughly 2100 s per LDM4TS run on ETTh1 H96 on one A800; the main table (p11) is 108 runs
and the pending multi-seed re-run (p11s) is another 108. A full sweep of every phase is on the order
of a few hundred GPU-hours. Run one phase at a time and check `STATUS.json`.

**Caveats that survive any reproduction** — the pending multi-seed re-run, the periodicity
inconsistency between the main and ablation tables, 1-of-20 point-accuracy wins, and the coverage
shortfall of the quantile head. All four are documented in
[`README.md`](README.md#known-limitations-and-caveats) and derived in
[`revision_docs/EXPERIMENT_AUDIT.md`](revision_docs/EXPERIMENT_AUDIT.md).

