# LDM4TS — Multi-View Conditional Fusion via Latent Diffusion for Time Series Forecasting

LDM4TS forecasts a univariate/multivariate time series by rendering **one** input series into
several complementary 2-D *views*, encoding those views with a frozen latent-diffusion VAE,
conditioning a trainable denoiser on them, and fusing the resulting latent evidence with a
temporal branch through a learned gate.

**Framing (corrected in this revision).** The three views — segmentation (SEG), Gramian angular
field (GAF) and recurrence plot (RP) — are *deterministic transforms of the same single series*.
This is **single-origin multi-view conditional fusion**, not "multi-source" fusion: there is no
second sensor, modality or data source. Earlier wording that implied multi-source fusion was
inaccurate and has been retracted throughout the manuscript, the response letter and this README.

## What this branch is

Branch `IF` is the working record for the **Information Fusion major revision**
(manuscript INFFUS-D-26-03131). It differs from `main`/`v2` in that every number reported in the
revised manuscript is produced by the runner in `experiments_runner/` and archived with its
command line, dataset hashes, code commit and environment — no hand-copied results.

Reviewers who want to check a specific number should start at
[`revision_docs/CLAIM_EVIDENCE_MATRIX.md`](revision_docs/CLAIM_EVIDENCE_MATRIX.md) and then read
the corresponding run directory under `experiments_runner/runs/`.

## Repository layout

```
run_ldm.py                  entry point for LDM4TS and for every baseline
src/LDM4TS/                 model: VE.py (views), model.py, FC.py, Embed.py, tools.py
src/LDM4TS/prob/            probabilistic variant (sampling + quantile head)
exp/ layers/ utils/         training loop, building blocks, metrics
data_provider/              loaders and splits (standard TSLib protocol)
experiments_runner/         queue generation, scheduler, aggregation, claim gate
experiments_runner/runs/    one directory per run: metrics.json, evidence.yaml, stdout.log
revision_docs/              response letter, audits, decisions, tables, archives
tests/test_smoke.py         cheap execution-path checks (no GPU required)
```

`models/`, `scripts/`, `logs/`, `dataset/`, `results/`, `checkpoints/` and `ckpt/` are
**intentionally untracked** (see `.gitignore`): they hold third-party baseline implementations,
downloaded data and multi-hundred-GB artefacts. Baseline files under `models/` are the unmodified
Time-Series-Library implementations and are also present on `main`.

## Installation

Experiments in this revision ran on Linux, CUDA 12.1, Python 3.9.25, PyTorch 2.3.1+cu121,
on NVIDIA A800-80GB GPUs.

Conda (recommended — this is the exact environment the results came from):

```bash
conda env create -n LDM4TS -f revision_docs/conda_env_LDM4TS.yml
conda activate LDM4TS
```

Without conda:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # pinned to the recorded environment
```

`revision_docs/pip_freeze_LDM4TS.txt` is the full `pip freeze` of the live environment and is the
authoritative record; `requirements.txt` is a pinned subset sufficient to run the forecasting
code, tests and the runner. The probabilistic baselines under `src/LDM4TS/prob/exp/` additionally
need `gluonts`, `pytorchts`, `CRPS` and `torch_timeseries`, which are **not** installed in the
recorded environment and are not needed for any number in the revision.

## Datasets

**No data is committed to this repository.** All nine datasets come from the official
HuggingFace mirror [`thuml/Time-Series-Library`](https://huggingface.co/datasets/thuml/Time-Series-Library),
which is the authoritative Time-Series-Library source (the Google/Baidu Drive folders in the
legacy README mirror the same snapshot; both were unreachable from our server, see
[`revision_docs/DATASET_PROVENANCE.md`](revision_docs/DATASET_PROVENANCE.md)).

```bash
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(repo_id="thuml/Time-Series-Library", repo_type="dataset",
                  local_dir="datasets_raw")
PY
```

Then make the files visible at the paths the scripts expect (`./dataset/<name>/<file>.csv`), by
symlink or copy:

| dataset | expected path | variates |
|---|---|---|
| ETTh1/ETTh2/ETTm1/ETTm2 | `./dataset/ETT-small/ETT{h1,h2,m1,m2}.csv` | 7 |
| Weather | `./dataset/weather/weather.csv` | 21 |
| Electricity (ECL) | `./dataset/electricity/electricity.csv` | 321 |
| Exchange | `./dataset/exchange_rate/exchange_rate.csv` | 8 |
| Traffic | `./dataset/traffic/traffic.csv` | 862 |
| ILI | `./dataset/illness/national_illness.csv` | 7 |

Every run records the SHA-256 of the CSV it read in its `evidence.yaml`. Across all 502 archived
runs each file has exactly one hash, so you can confirm your copy matches ours before comparing
numbers.

VisionTS (one of the baselines) additionally needs the ImageNet-pretrained MAE checkpoint at
`ckpt/mae_visualize_vit_base.pth`; it is untracked and must be downloaded separately.

## Reproducing a single run

Direct invocation (ETTh1, horizon 96, the main-table configuration):

```bash
conda activate LDM4TS
python run_ldm.py --task_name long_term_forecast --is_training 1 \
  --model_id ETTh1_96_96_s1_full --model LDM4TS --data ETTh1 \
  --root_path ./dataset/ETT-small/ --data_path ETTh1.csv --features M \
  --seq_len 96 --label_len 48 --pred_len 96 --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 128 --d_ldm 256 --d_fusion 256 --e_layers 2 --n_heads 2 \
  --train_epochs 10 --batch_size 32 --num_workers 4 --itr 1 --des IF \
  --output_type full --inference_steps 20 --seed 1
```

Preferred: go through the runner, which writes the evidence record for you:

```bash
python experiments_runner/run_experiment.py --exp_id demo_ETTh1_pl96_s1 \
  --purpose "single-run demo" --seed 1 \
  --data_files ./dataset/ETT-small/ETTh1.csv \
  -- --task_name long_term_forecast --is_training 1 --model LDM4TS ...  # same flags as above
```

This produces `experiments_runner/runs/demo_ETTh1_pl96_s1/{metrics.json,evidence.yaml,stdout.log}`.

`--output_type` selects the ablation variant: `full`, `without_seg`, `without_gaf`, `without_rp`,
`without_VE`, `without_TE`, `without_TC`, `without_FC`, `without_ldm`, `simple_add`.

## Reproducing the tables end-to-end

Four steps, in this order. Full commands, the phase→queue→table mapping, GPU budgets and the
checks are in **[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md)**.

```bash
# 1. generate a queue for a phase (writes experiments_runner/queue_<phase>.jsonl)
python experiments_runner/gen_queue.py p11

# 2. drain it across GPUs (resumable: completed runs are skipped)
python experiments_runner/scheduler.py --queue experiments_runner/queue_p11.jsonl \
    --gpus 0,1 --slots_per_gpu 1

# 3. aggregate every run into CSV/JSON/LaTeX tables + claim_facts.json
python experiments_runner/aggregate.py

# 4. gate: assert the prose matches the regenerated tables
python experiments_runner/verify_claims.py
```

Step 3 recomputes each cell's mean and spread from `metrics.json` alone and checks the
MAE ≤ √MSE invariant on every run; step 4 fails non-zero if any number in the manuscript or the
response letter disagrees with `aggregated/claim_facts.json`, and it also *forbids* a list of
retracted phrasings (stale coverage values, seed language, significance claims). Step 4 reads
`../paper_working/revised/`, so it only runs inside the full working tree.

## Where the evidence lives

| what | where |
|---|---|
| per-run metrics | `experiments_runner/runs/<exp_id>/metrics.json` |
| per-run provenance | `experiments_runner/runs/<exp_id>/evidence.yaml` |
| per-run raw log | `experiments_runner/runs/<exp_id>/stdout.log` |
| aggregated tables | `experiments_runner/aggregated/{summary.csv,summary.json,table_*.tex}` |
| machine-readable claim source | `experiments_runner/aggregated/claim_facts.json` |
| dated immutable snapshot | `revision_docs/results_archive/<UTC-date>/` |
| tables copy shipped with the letter | `revision_docs/tables/` |

`evidence.yaml` records the exact command line, the code commit, start/end time, dataset SHA-256
hashes, GPU model, Python/Torch/CUDA versions and the resulting metrics. `exp_id` encodes the
phase, dataset, horizon, variant and replicate index, e.g. `p11_ETTh1_pl96_s1`.

Snapshots are produced with `python experiments_runner/make_archive.py`, which copies the
aggregated tables, every `metrics.json`/`evidence.yaml`, `STATUS.json` and the queue files, and
records the paths and sizes of the excluded `stdout.log` files.

## Revision documents

Everything a reviewer needs is under [`revision_docs/`](revision_docs/):

- [`response_letter.tex`](revision_docs/response_letter.tex) / [`response_letter.pdf`](revision_docs/response_letter.pdf) — the point-by-point response (60 items).
- [`EXPERIMENT_AUDIT.md`](revision_docs/EXPERIMENT_AUDIT.md) — independent adversarial audit of the experimental record; the source of the caveats below.
- [`ACCEPTANCE_REVIEW.md`](revision_docs/ACCEPTANCE_REVIEW.md) — reviewer-by-reviewer assessment of whether each item is actually answered.
- [`OPTIMIZATION_LOG.md`](revision_docs/OPTIMIZATION_LOG.md) — every honest code/config improvement with its re-measurement (no number editing).
- [`CLAIM_EVIDENCE_MATRIX.md`](revision_docs/CLAIM_EVIDENCE_MATRIX.md) — claim → evidence → status.
- [`tables/`](revision_docs/tables/) — the LaTeX tables and `claim_facts.json` used by the manuscript.
- [`P16_BASELINE_FINDING.md`](revision_docs/P16_BASELINE_FINDING.md) — the same-protocol baseline comparison and its honest conclusion.
- [`P15_CALIBRATION_FINDING.md`](revision_docs/P15_CALIBRATION_FINDING.md) — interval coverage of the sampler versus the quantile head.
- [`DATASET_PROVENANCE.md`](revision_docs/DATASET_PROVENANCE.md), [`AUTHOR_DECISIONS.md`](revision_docs/AUTHOR_DECISIONS.md), [`EXPERIMENT_PLAN.md`](revision_docs/EXPERIMENT_PLAN.md), [`REVIEW_MAPPING.md`](revision_docs/REVIEW_MAPPING.md), [`results_archive/`](revision_docs/results_archive/).

## Known limitations and caveats

These mirror [`revision_docs/EXPERIMENT_AUDIT.md`](revision_docs/EXPERIMENT_AUDIT.md). They are
stated here so that nobody reads a stronger claim into the repository than the data supports.

**1. The replicates in the published tables are not distinct seeds.** In the code that produced
those tables `--seed` had no effect: `run_ldm.py` seeded every RNG from a hard-coded constant, and
`args.seed` reached only `utils/augmentation.py`, which is inactive because all 508 runs left
`--augmentation_ratio` at 0. Every "3-replicate" cell is therefore **three independent training
runs of one identical configuration**, and the ± is run-to-run (GPU/cuDNN non-determinism)
variation, not seed variance. The plumbing is now fixed — `set_seed()` seeds `random`, `numpy`,
`torch`, both CUDA generators and `PYTHONHASHSEED` before anything is constructed, and the
probabilistic sampler derives its base seed from `--seed` instead of a hard-coded 42 — and the fix
is verified without a GPU (seeds 1/2/3 give different draws, same seed reproduces).
**The multi-seed re-run is still pending**: the queue exists
(`experiments_runner/queue_p11s.jsonl`) and has been started, but no cell has completed and nothing
from it enters any table, so the published tables come from repeated independent runs, not distinct
seeds. Do not read seed variance, confidence intervals or paired
significance out of these numbers.

**2. The main tables and the ablation/lookback tables are not the same model.** The per-dataset
periodicity correction (`--periodicity 24`, from `OPTIMIZATION_LOG.md` O1) was applied to phases
p13/p14/p19 only; p01/p11/p12/p15/p15b/p16 ran with the default 96. The gap is 1.25% (ETTh1 H96)
to 2.00% (Weather H96) in MSE, in the *unfixed* tables' disfavour. The ablation `full` row is
therefore not the main-table model, and the baseline comparison is against the un-corrected
version of our own method.

**3. Point accuracy is not state of the art.** In a same-protocol rerun of seven baselines that we
ran ourselves (identical data hashes, splits, `d_model=128`, 10 epochs, batch 32, metric code),
LDM4TS is best in **1 of 20** dataset × horizon settings. It beats TimesNet and TimeMixer fairly
consistently and trails TimeXer and PatchTST. VisionTS is reported separately as pretrained
cross-modal transfer, not an equal-budget competitor: it trains 55,808 of 111.9M ImageNet-pretrained
parameters where LDM4TS trains 7.5M of 200.6M from scratch.

**4. The model is not calibrated.** Diffusion sampling gives mean PICP@90 of **0.0619** against a
0.90 nominal level — intervals roughly 15× too narrow. The added quantile head lifts this to mean
**0.8137** over 18 runs, range **0.698–0.873**, still short of 0.90, with ETTh2 H192 reaching only
0.698. "Calibrated" is not claimed anywhere, and must not be claimed without the quantile head and
without stating that range.

**5. View complementarity is only weakly supported.** Of 12 view-removal comparisons only 5 resolve
above the run-to-run noise floor, and in 3 removing a view *helps*. RP is the most consistently
useful view. Do not claim that all three views are individually necessary.

**6. Lookback length is dataset-dependent.** Longer context helps monotonically on Weather
(−11.1% MSE at L=512) but hurts on ETTh1, where L=96 is best. The earlier "512 is optimal" claim is
not supported as a general statement.

**7. Four runs are excluded from the aggregation as degraded, and the exclusion is recorded.**
Three Traffic runs hit CUDA OOM during GAF/RP view construction and silently fell back to the
segmentation view (so they are effectively ablations); one TimesNet ETTh1 H720 baseline diverged
(train loss down, validation and test up monotonically). See `excluded_degraded_runs` in
`claim_facts.json`; `aggregate.py --include-degraded` reproduces the un-excluded numbers.

**8. Coverage gaps.** No robustness / view-corruption experiments exist. No zero-shot runs exist.
The VAE evidence is downstream MSE plus a small reconstruction table, and the fusion (p14) and
lookback (p19) ablations are single-replicate while the view ablation (p13) is two-replicate.
A handful of cells are still incomplete; `aggregated/pending_cells.json` lists them.

**9. Ad hoc replicates and commit drift.** Phases p01 and p11 duplicate 8 identical configurations
and must not be counted as independent confirmations of each other (they are useful only as a noise
floor). Runs within some multi-replicate cells were produced under different code commits; one of
those commits changed the SEG view's normalisation from global to per-sample/per-channel min-max.
Every run's commit hash is in its `evidence.yaml`.

## Smoke tests

Cheap execution-path checks on random tensors — they verify shapes, `output_type` routing, that the
prediction loss reaches the U-Net while the VAE stays frozen, that sampling works, that a fixed seed
is reproducible, and that the forecast does not depend on the decoder's future placeholder (no
target leakage). They are **not** scientific results and need no data:

```bash
conda activate LDM4TS
python -m pytest tests/test_smoke.py -v      # or: python tests/test_smoke.py
```

## License and citation

Code is released under the terms in [`LICENSE`](LICENSE). Baseline implementations under `models/`
belong to their original authors (Time-Series-Library). Citation details will be added once the
manuscript's status is final.

