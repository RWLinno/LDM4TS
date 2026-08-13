# EXPERIMENT_AUDIT.md — adversarial audit of the P0–P1 experimental record

Date: 2026-08-13. Auditor role: independent, read-only. Branch `IF`.
Scope: 508 run directories under `experiments_runner/runs/` (502 with `metrics.json`,
497 with usable MSE/MAE), `STATUS.json`, `aggregated/summary.{json,csv}`, per-run
`stdout.log`, and the code paths that produce the numbers.
Nothing in this audit modified any table, the paper, the response letter, the runner,
the queues, the watchdog, or the GPUs.

---

## 1. Summary verdict

**The measured numbers are internally clean; the experimental *design* has three defects that a
reviewer can find from the artifacts alone.** No fabricated, impossible or NaN metric exists:
0 of 497 runs violate MAE <= sqrt(MSE), 0 NaN/inf, 0 zero metrics, 0 tracebacks, and the
aggregator reproduces my independent recomputation on all 270 comparable rows with 0 mismatches.
The previously-found checkpoint-collision bug has **not** recurred in p03/p04/p13/p14.

Three findings are serious and are ordered by how badly they would hurt if a reviewer found them
first:

1. **A1 (critical) — the "3 seeds" are not seeds.** `run_ldm.py:19-22` hard-codes
   `fix_seed = 2024` and seeds `random`/`torch`/`numpy` with that constant. The `--seed`
   value is parsed into `args.seed` but is only ever consumed by `utils/augmentation.py`,
   which is dead code here because every one of the 508 runs leaves `--augmentation_ratio`
   at its default 0. **`--seed` therefore has no effect on initialisation, shuffling or
   training.** All 112 multi-seed cells are repeated runs of one identical configuration, so
   the "mean ± std over 3 seeds" in the main tables is a measure of GPU/cuDNN
   non-determinism, not of seed variability. This directly contradicts what R1.12, R5.3 and
   R7.9 asked for, and the paper would be claiming a form of uncertainty quantification it
   did not perform.

2. **A2 (critical) — the main table and the ablation tables describe different models.**
   The O1 periodicity fix (`--periodicity 24`) was applied to p13, p14 and p19 only. p01, p11,
   p12, p15, p15b and **all of p16** ran with the default `periodicity=96`. For ETTh1 pl96 the
   same nominal config gives MSE 0.3873 in the main table (p11) and 0.3824 in the ablation
   baseline (p13/p14 `full`), a 1.25% gap; on Weather pl96 it is 0.1696 vs 0.1662, a 2.00% gap.
   The ablation "full" row is thus not the main-table model, and the baselines were compared
   against the **un-fixed** version of our own method.

3. **A3 (high) — 8 of the 11 incomplete cells are in no active queue and will never finish.**
   The scheduler is draining `queue_remaining.jsonl`, which contains only the 3 running
   Weather/VisionTS jobs. The other 8 gaps (2x p15, 1x p15b, 4x TimesNet, 1x Weather VisionTS
   pl96) sit in retired queue files. Left alone, p15/p15b keep 2-seed cells and the baseline
   table keeps 5 permanent holes.

Beyond these, the two headline scientific conclusions already recorded in
`P15_CALIBRATION_FINDING.md` and `P16_BASELINE_FINDING.md` **hold and strengthen** under
independent recomputation, with one correction: the quantile head's coverage range is wider and
worse than the "0.81–0.87" currently claimed (see A7).

---

## 2. Anomaly table

Severity: **critical** = affects a claim or a reviewer answer; **high** = affects a table's
validity or completeness; **medium** = must be disclosed or footnoted; **low** = cosmetic/no action.

| # | Severity | Finding | Exact numbers | Affected run IDs |
|---|----------|---------|---------------|------------------|
| A1 | critical | `--seed` is never applied. `run_ldm.py:19-22` uses `fix_seed=2024`; `args.seed` reaches only `utils/augmentation.py`, gated on `augmentation_ratio > 0`, which is 0 in **508/508** runs. "Seed std" is run-to-run non-determinism. | Identical-config, identical-seed replicates (p01 vs p11, same command, both `--seed 1`) differ by median \|dMSE\|=0.000219, max 0.002014. Across-"seed" p11 spread: median 0.003290, max 0.059656 — only 15.0x the pure replicate noise, i.e. the same order. Epoch-1 train loss is identical to 4dp across "seeds" in 72/112 cells (64.3%) and to 6dp in 25/112 (22.3%); max relative epoch-1 spread over all cells is 3.6e-02. Same-GPU pairs differ by median 1.4e-06 vs different-GPU 2.7e-06 (1.9x) — consistent with kernel non-determinism, not seeding. | All 112 multi-seed cells: every `p11_*` (108), `p12_*` (144), `p13_*` (32), `p15_*` (16), `p15b_*` (17) |
| A2 | critical | Periodicity (O1) applied inconsistently, so ablations/lookback use a different model than the main table and the baseline comparison. | `--periodicity 24`: p13 (32/32), p14 (16/16), p19 (8/8). Absent (default 96): p01 8, p03 8, p04 8, p11 108, p12 144, p15 18, p15b 18, p16 140. ETTh1 pl96 `full`: 0.3824 (per=24) vs 0.3873 (per=96) = −1.25%. Weather pl96: 0.1662 vs 0.1696 = −2.00%. | p13/p14/p19 (fixed) vs p01/p11/p12/p15/p15b/p16 (unfixed) |
| A3 | high | 8 of 11 missing cells are in no queue the scheduler is draining. | `queue_remaining.jsonl` has 71 entries, 68 already done, 3 running. Orphans: `p15_ETTh1_pl96_s3`, `p15_ETTh2_pl192_s1` (in retired `queue_p15`/`queue_retry`), `p15b_ETTm2_pl96_s3` (`queue_p15b`), `p16_ETTm1_TimesNet_pl720_s1`, `p16_ETTm2_TimesNet_pl336_s1`, `p16_ETTm2_TimesNet_pl720_s1`, `p16_Weather_TimesNet_pl96_s1`, `p16_Weather_VisionTS_pl96_s1` (`queue_p16`). | the 8 listed |
| A4 | high | Three main-table Traffic runs silently degraded: GAF/RP view construction hit CUDA OOM and **fell back to the segmentation view**, so they are effectively `without_gaf`/`without_rp` runs reported as `full`. Metrics were still written and the runs count as completed. | `p11_Traffic_pl192_s1`: 1093 fallbacks (682 gaf, 411 rp). `p11_Traffic_pl96_s1`: 106 (all gaf). `p11_Traffic_pl96_s3`: 106 (all gaf). Reported 3-seed means built on these: pl96 MSE 0.4819 (2 of 3 runs affected), pl192 MSE 0.4775 (1 of 3 affected). pl336/pl720 clean. | `p11_Traffic_pl96_s1`, `p11_Traffic_pl96_s3`, `p11_Traffic_pl192_s1` |
| A5 | high | 12 multi-seed cells average runs built from **different code commits**, and for p11 ETTh1 the intervening commit rewrote `src/LDM4TS/VE.py` (vectorised SEG/GAF/RP). The SEG path also changed from a global min-max (`normalize_minmax`, whole-tensor min/max) to a **per-sample, per-channel** min-max — a semantic change, not a pure refactor. | 26 distinct `code_commit` values across 502 runs; per phase: p16 10, p14 6, p11 5, p13 5, p19 3. p11 ETTh1 pl96: seed1 `a3ebf2bc`, seed2 `9f1f7030`, seed3 `0ec98d41`; VE.py changed between `9f1f7030` and `0ec98d41` (36 insertions, 46 deletions). Seed-3 MSE is the outlier in 3 of 4 ETTh1 cells (pl96 0.3840 vs 0.3889/0.3889; pl720 0.5455 vs 0.5678/0.5678). | `p11_ETTh1_pl{96,192,336,720}_s3`, `p11_Exchange_pl192_*`, `p12_ECL_pl{336,720}_p10_s3`, `p13_Weather_full_pl96_*`, `p13_Weather_without_gaf_pl192_*`, `p13_Weather_without_seg_pl{96,192}_*`, `p15_ETTm2_pl96_s3` |
| A6 | high | p13 view-ablation conclusions are not resolved by the data: 7 of 12 comparisons are inside the run-to-run noise, and in 3 of them removing a view **helps**. | Effects vs local within-cell spread: ETTh1 pl192 `without_seg` −0.83% (spread 0.0037 → within noise), `without_gaf` −0.08% (within noise); Weather pl192 `without_gaf` −0.99%, `without_rp` −1.98% (spread 0.0022; `without_rp` resolves). Weather pl96: all three effects (+4.16/+3.22/+7.31%) are inside a 0.020461 within-cell spread. Resolved above noise: 5/12. | all 32 `p13_*` |
| A7 | high | The quantile head does **not** reach the claimed 0.81–0.87 coverage band on all cells. Two of six cells fall below it, and one badly. | p15b QPICP@90 by cell: ETTh1 pl96 0.8729, ETTm2 pl96 0.8449, ETTh1 pl192 0.8402, ETTh2 pl96 0.8275, **ETTm2 pl192 0.7998**, **ETTh2 pl192 0.6976**. Overall mean 0.8120, min 0.6975, max 0.8729 against nominal 0.90. Worst gap to nominal 0.2024. | `p15b_ETTh2_pl192_s{1,2,3}` (0.6975–0.6977), `p15b_ETTm2_pl192_s{1,2,3}` (0.7892–0.8067) |
| A8 | medium | `p16_ETTh1_TimesNet_pl720_s1` is **misconfigured/diverging, not merely weak**: train loss falls while validation and test loss climb monotonically, and early stopping keeps the epoch-2 checkpoint. | Train 0.6394 → 0.2855; Vali 1.6673 → 1.9426; Test 0.5459 → 1.4729 over 5 epochs. Final MSE 0.9974 / MAE 0.7262 = 1.78x ours, vs DLinear 0.5055 on the same cell. Note the model's *best* test loss (0.5459, epoch 1) is competitive — the reported number reflects a validation-selection failure, not the method's capability. | `p16_ETTh1_TimesNet_pl720_s1` |
| A9 | medium | 9 of 189 adjacent-horizon pairs are non-monotonic (longer horizon has lower MSE). Two are large and have an identified cause: ETTh1 few-shot pl336 never converges (validation stalls at ~1.7 with test loss 0.84 while pl720 reaches 0.53). | `p12 ETTh1 p5` pl336 0.8496 → pl720 0.5284 (−37.80%); `p12 ETTh1 p10` 0.8133 → 0.5246 (−35.50%); `p11 ILI` pl24 2.4717 → pl36 2.2689 (−8.20%); `p12 ETTm1 p10` pl336 0.5154 → pl720 0.4778 (−7.30%); `p11 ILI` pl48 2.3349 → pl60 2.2008 (−5.74%); `p12 ETTm1 p5` pl336 0.4982 → pl720 0.4729 (−5.08%); `p16 ETTh1 PatchTST` pl336 0.5159 → pl720 0.5027 (−2.56%); `p16 ETTh1 TimeMixer` pl96 0.4746 → pl192 0.4689 (−1.18%); `p11 Traffic` pl96 0.4819 → pl192 0.4775 (−0.93%, and A4 applies). | as listed |
| A10 | medium | Diffusion-sampling "seed" variation in p15 is also hard-coded: `LDM4TS_PE.py:379` sets `base_seed = 42` and `:400` `base_seed + i*17`, and `:302` re-seeds from a *global* RNG draw. Sample spread is therefore not controlled by `--seed` either. | `p15_ETTh1_pl96_s1` vs `_s2` are identical to 4dp on every metric: MSE 0.3840/0.3840, MAE 0.4073/0.4073, CRPS 0.0144/0.0144, QICE 0.1749/0.1749, PICP90 0.0206/0.0206, MPIW90 0.0216/0.0216. Only NLL differs (26812.56 vs 26784.14). This is the single cell with exactly 0.0 std in both MSE and MAE. | `p15_ETTh1_pl96_s1`, `p15_ETTh1_pl96_s2` |
| A11 | medium | 35 rows of `summary.csv` report `mse_std = 0.0` with `n_seeds > 1`. Faithful to the data, but if printed as "± 0.0000" it advertises A1. | 39/112 cells (34.8%) have MSE std rounding to 0.0000 at 4dp; 43/112 (38.4%) for MAE; 66/112 (58.9%) at 3dp. p12 is the worst phase: median relative std 0.0045%. | 35 `summary.csv` rows, mostly `p12_*` and `p11_ETTm1_pl96_*` |
| A12 | medium | Ablation depth is below what R1.11/R7.14 asked: p14 is **single-seed**, p13 is 2-seed, p19 single-seed. p14's `without_VE` effect is within noise in 2 of 4 cells. | p14: 16 cells x 1 seed. p13: 16 cells x 2 seeds. p19: 8 cells x 1 seed. p14 `without_VE`: ETTh1 pl96 +0.45% and Weather pl192 +0.87% both < the 0.002014 replicate noise floor. | all `p14_*` (16), `p19_*` (8) |
| A13 | low | p01 and p11 duplicate 8 identical configurations (same command, same seed) and write to the **same** checkpoint path. Harmless here — no variant collision, and it usefully calibrates the noise floor — but the pairs must not be counted as independent evidence. | 8 shared checkpoint paths / 8 duplicated `model_id`s, all `p01_{ETTh1,Weather}_pl{96,192,336,720}_s1` vs `p11_...`. All 502 runs encode `_s<seed>` in `model_id`, so seeds cannot overwrite each other. | 8 p01/p11 pairs |
| A14 | low | 5 run directories hold a partial `metrics.json` (losses/params only, no MSE) plus a complete-looking `evidence.yaml`. Any consumer that keys on directory existence will treat them as done; `aggregate.py` correctly does not. | `p15_ETTh1_pl96_s3` (elapsed 6306.9s), `p15_ETTh2_pl192_s1` (4732.0s), and the 3 live Weather VisionTS runs whose `evidence.yaml` records a stale `elapsed_seconds` of 12.7/12.3/11.9s from an earlier OOM attempt. | as listed |

### Categories checked where I found nothing wrong

- **Metric validity**: 497 usable runs, **0** MAE > sqrt(MSE) violations, **0** NaN/inf, **0** zero
  or negative metrics, **0** `sqrt_mse` inconsistencies (all match `sqrt(mse)` to 1e-6), and every
  `mae_le_sqrt_mse` flag is `true`. MSE range 0.089124 (`p11_Exchange_pl96_s3`) to 2.471994
  (`p11_ILI_pl24_s3`); the ILI top end is normal for that dataset. R7.8's impossible few-shot
  values are gone: all 144 p12 runs pass. The 505 `nan|inf` log hits are all the benign
  `Validation loss decreased (inf --> ...)` initialisation line.
- **Checkpoint-collision / suspicious identity within variant families**: **0** duplicate
  metric groups at 8dp in p03, p04, p13 and p14 — the bug class that previously bit does not
  recur. The 45 collision groups at 4dp are all coarse-rounding artifacts: **none** is an exact
  float match except the p15 pair in A10, and every cross-phase pair (p01/p11, p03/p04) differs
  in full precision.
- **Implausibly large seed variance**: none. Max relative std over 112 cells is 5.72%
  (`p13_Weather_without_rp_pl96`), and only 1 cell exceeds 5%. There is no blown-up run.
- **Training health**: **0** tracebacks, **0** RuntimeError/AssertionError, **0** killed runs,
  **0** runs early-stopping at epoch 1–2 (patience is 3 via `--patience`, default in
  `run_ldm.py:131`; `utils/tools.py:29` default 7 is not what is used). Epoch usage is healthy:
  104 runs used all 10, the rest 4–9. Only 2 runs show a non-decreasing train loss
  (`p11_Traffic_pl336_s1`, `p11_Traffic_pl96_s1`), both Traffic-OOM-related.
- **Baseline model-specific args**: all 7 baselines are correctly configured. TimeMixer explicitly
  receives `--down_sampling_layers 3 --down_sampling_window 2 --down_sampling_method avg` on all
  20 runs; the args that look "missing" for the others (`moving_avg`, `patch_len`, `stride`,
  `top_k`, `num_kernels`, `d_ff`, `periodicity`) all fall back to `run_ldm.py` defaults that equal
  the official published values (25, 16, 8, 5, 6, 768, 96). Every baseline got the identical
  `--d_model 128 --e_layers 2 --train_epochs 10 --batch_size 32` budget. **Only A8 looks broken;
  the rest are legitimately weak.**
- **Data provenance**: all 9 dataset files have exactly **one** SHA-256 across all 502 runs. No
  silent data swap.
- **Aggregator fidelity**: 270 of 286 `summary.csv` rows recomputed independently, **0**
  mismatches in mean or seed count. The 16 unmatched rows are p03/p04, where the CSV writes
  `pred_len=0` because those exp_ids carry no `pl` token (all are genuinely pl96) — a labelling
  quirk, not a data error. `invariant_violations: 0` is confirmed.
- **Horizon monotonicity**: 180 of 189 adjacent pairs are monotonic (95.2%); the 9 exceptions are
  itemised in A9.

---

## 3. Completeness matrix

Usable cells (a cell = one completed run with MSE/MAE).

| Phase | Design | Complete | Missing | Seeds per cell | Notes |
|-------|--------|----------|---------|----------------|-------|
| p01 | 2 ds x 4 pl x 1 | 8/8 | 0 | 1 | sanity; duplicates p11 (A13) |
| p03 | 2 ds x 4 VAE modes | 8/8 | 0 | 1 | single seed only |
| p04 | 2 ds x 4 TC modes | 8/8 | 0 | 1 | single seed only |
| p11 | 9 ds x 4 pl x 3 | **108/108** | 0 | 3/3 in all 36 cells | but see A1 (not real seeds), A4 (3 Traffic runs degraded), A5 (commit drift) |
| p12 | 6 ds x 4 pl x 2 pct x 3 | **144/144** | 0 | 3/3 in all 48 cells | see A1, A9 |
| p13 | 2 ds x 4 views x 2 pl x 2 | 32/32 | 0 | 2/2 in all 16 cells | 2 seeds, not 3 (A12) |
| p14 | 2 ds x 4 ops x 2 pl x 1 | 16/16 | 0 | 1/1 in all 16 cells | single seed (A12) |
| p15 | 3 ds x 2 pl x 3 | **16/18** | 2 | 2 cells at 2 seeds | `p15_ETTh1_pl96_s3`, `p15_ETTh2_pl192_s1` orphaned (A3) |
| p15b | 3 ds x 2 pl x 3 | **17/18** | 1 | 1 cell at 2 seeds | `p15b_ETTm2_pl96_s3` orphaned (A3) |
| p16 | 5 ds x 7 models x 4 pl x 1 | **132/140** | 8 | 1 | 5 fully absent + 3 running |
| p19 | 2 ds x 4 sl x 1 | 8/8 | 0 | 1 | single seed (A12) |
| **Total** | | **497** | **11** | | |

### p16 baseline completion, per model (of 20 cells each)

| Model | Complete | Missing cells |
|-------|----------|---------------|
| DLinear | 20/20 | — |
| PatchTST | 20/20 | — |
| TimeXer | 20/20 | — |
| iTransformer | 20/20 | — |
| TimeMixer | 20/20 | — |
| TimesNet | **16/20** | ETTm1 pl720, ETTm2 pl336, ETTm2 pl720, Weather pl96 |
| VisionTS | **16/20** | Weather pl96 (orphaned), Weather pl192/pl336/pl720 (running now) |

### Tables that rest on fewer seeds than a reader would assume

- **p15 / p15b**: `ETTh1 pl96`, `ETTh2 pl192` and `ETTm2 pl96` are **2-seed** cells presented
  alongside 3-seed cells. Do not write "3 seeds" for the probabilistic table as it stands.
- **p14 fusion table**: 1 seed per cell. **p19 lookback**: 1 seed per cell. **p13**: 2 seeds.
  R1.11/R7.14 asked for multi-dataset *and* replicated ablations.
- **p16**: single seed (seed 1) by design, versus 3-run means for our model — already disclosed in
  `P16_BASELINE_FINDING.md` and must stay disclosed.
- **Every** multi-seed cell: the replication is real but it is not seed replication (A1).

---

## 4. ETA to drain the queue

**Basis.** `STATUS.json` (updated `2026-08-13T00:03:07`) shows `--gpus 0,1 --slots_per_gpu 3`
= 6 slots, but only **3 jobs** are actually `running` (the rest of that queue is
`skipped(done)`), so effective concurrency is 3. Server clock at audit time was
`2026-08-13 02:52 UTC`, i.e. the running jobs have been alive **2.82 h**. Both GPUs are at 100%
utilisation (62.6 GB / 31.5 GB of 81.9 GB used). Per-epoch cost is read directly from the live
logs; the epoch budget is 10 with `--patience 3`, and completed VisionTS runs used a median of
**5** epochs (observed range 4–7).

### In-flight (the only work the scheduler will actually do)

| Run | Epochs done | Measured s/epoch | Remaining @10 ep | Remaining @7 ep |
|-----|-------------|------------------|------------------|-----------------|
| `p16_Weather_VisionTS_pl192_s1` | 2 | 3244 | 7.21 h | 4.51 h |
| `p16_Weather_VisionTS_pl336_s1` | 2 | 3232 | 7.18 h | 4.49 h |
| `p16_Weather_VisionTS_pl720_s1` | 6 | 1423 | 1.58 h | 0.40 h |

They run concurrently, so wall-clock is the **max**, not the sum:
**≈ 4.5 h if they early-stop near the observed median, ≈ 7.2 h worst case (full 10 epochs).**
None is hung — all three are advancing at a stable s/iter and writing checkpoints.

### The 8 orphaned cells (need a queue before they will ever run)

Estimated from measured medians per phase/model: TimesNet on ETTm* 3.11 h, TimesNet on Weather
2.10 h, p15 1.40 h, p15b 0.44 h, Weather VisionTS 6.30 h (live 3238 s/epoch x 7).

| Cell | Est. |
|------|------|
| `p15_ETTh1_pl96_s3` | 1.40 h |
| `p15_ETTh2_pl192_s1` | 1.40 h |
| `p15b_ETTm2_pl96_s3` | 0.44 h |
| `p16_ETTm1_TimesNet_pl720_s1` | 3.11 h |
| `p16_ETTm2_TimesNet_pl336_s1` | 3.11 h |
| `p16_ETTm2_TimesNet_pl720_s1` | 3.11 h |
| `p16_Weather_TimesNet_pl96_s1` | 2.10 h |
| `p16_Weather_VisionTS_pl96_s1` | 6.30 h |
| **serial total** | **21.0 h** |

At 3 concurrent slots ≈ **7.0 h**; at 6 slots ≈ **3.5 h**. TimesNet pl720 on ETTm* is the tail
risk — the slowest completed TimesNet run took 5.71 h.

### Bottom line

- **Current queue as configured: ≈ 4.5 h (likely) to 7.2 h (worst case), then the scheduler
  stops with 8 cells still missing** and writes `/root/exp_all_done.flag`, which will read as
  "everything finished".
- **To actually close the matrix: ≈ 7 h more** after that (3 slots), i.e. **≈ 11.5–14 h total**.
- Re-running the affected phases for A1 (real seeds) or A2 (uniform periodicity) is a much
   larger job and is **not** included: p11+p12 alone is 252 runs at a measured median of ~2084 s
  and ~1851 s = 137 GPU-hours, ≈ 22.8 h wall-clock at 6 slots.

---

## 5. Reviewer coverage

### Backed by finished evidence

| Item | Evidence | Strength |
|------|----------|----------|
| R7.8 (impossible few-shot MAE > sqrt(MSE)) | 144/144 p12 runs, 0 violations, invariant checked per run | **Fully answered.** The cleanest win in the set. |
| R3.2, R3.3, R4.4, R7.11 (probabilistic / CRPS-QICE inconsistency) | 16 p15 + 17 p15b runs with PICP/MPIW/NLL/reliability | **Answered, and stronger than claimed.** Sampling PICP@90 mean **0.0619** (min 0.0206, max 0.1088) vs nominal 0.90 — 14.6x too narrow, with NLL 1.06e3–1.71e6. The quantile head lifts this to mean **0.8120** (see A7 for the caveat). MPIW@90 0.0579 → 1.3539. R4.4 is explained: CRPS (0.0144–0.0625) and QICE (~0.16) look fine while coverage collapses. |
| R7.10, R5.2, R1.9, R3.4 (baseline fairness) | 132 same-protocol baseline runs, 7 models, identical budget | **Answered on protocol.** Verified: identical `d_model 128`, `e_layers 2`, 10 epochs, batch 32, same data hashes, same metric code, correct model-specific args. The honest conclusion stands — LDM4TS wins **1 of 20** dataset x horizon settings. |
| R1.2, R5.1, R7.5 (frozen VAE) | 8 p03 runs | **Partially answered.** `frozen` (0.3889) ≈ `trainable` (0.3889, within noise) and both beat `ts_ae`/`direct` (+3.18/+3.19%) on ETTh1. Single seed, and no reconstruction-error table, which is what R1.2/R7.5 specifically asked for. |
| R1.3, R4.8, R7.7 (text conditioning) | 8 p04 runs | **Answered, negatively.** On ETTh1 `tc_none` is *best* (0.3840) and `tc_bert` worst (0.3889); the whole spread is 1.28% and BERT-vs-numeric_text is within noise. Supports D6.2. |
| R3.5, R1.5 (fusion mechanism, not just removal) | 16 p14 runs | **Answered, and the strongest positive result in the paper.** `without_TE` costs +85.98% MSE on ETTh1 pl96 and +32.80% on Weather pl96; `simple_add` costs +2.33–6.35%. The gate/fusion operator demonstrably matters. Caveat: single seed, and `without_VE` is within noise in 2 of 4 cells. |
| R4.5 (Fig5a said 512 optimal but main experiments used 96) | 8 p19 runs | **Answered, and it contradicts the paper's earlier claim.** Longer lookback helps on **Weather** (monotonic: 0.1665 → 0.1530 → 0.1522 → 0.1480, −11.08% at sl512) but **hurts on ETTh1**, where sl96 is best (0.3825) and sl192 is worst (0.4203, +9.88%); sl336 0.3865, sl512 0.4054. "512 is optimal" is **not** supported as a general claim — it is dataset-dependent. Note both are single-seed and, per A2, use `periodicity=24` unlike the main table. |
| R1.1, R4.2, R4.7 (view complementarity) | 32 p13 runs | **Weakly answered — do not overstate.** Only 5 of 12 comparisons resolve above noise, and removing a view *helps* in 3 (A6). RP is the most consistently useful view (+3.00% on ETTh1 pl192, +7.31% on Weather pl96). |
| R1.12, R5.3, R7.9 (std / CI / significance) | 108 p11 + 144 p12 runs | **NOT answered as intended (A1).** Three runs per cell exist, but they are non-determinism replicates, not seeds. Paired significance tests on these would be invalid. |

### Still uncovered

| Item | Status |
|------|--------|
| R4.6, R7.12 (robustness / view corruption) | **No runs exist.** Confirmed: no corruption/noise/missing-value phase in `runs/`. Matches D6.5. |
| R1.4, R3.9 (zero-shot leakage, 6 vs 8 scenarios) | **No zero-shot runs exist.** The largest honesty gap, already flagged as D6.1. |
| R1.5 (gate value distribution across datasets) | Only indirect (p14 branch isolation). No gate-distribution figure data. |
| R1.2, R7.5 (VAE reconstruction error) | p03 gives downstream MSE only, not reconstruction error. |
| R7.13 (efficiency, 6.7M excludes frozen components) | Not in this run set. Note the audit confirms the asymmetry: LDM4TS trains 7.5M of 200.7M params; VisionTS trains **55,808** of 111.9M. |
| R1.11, R7.14 (ablation breadth) | Partially: 2 datasets, but 1–2 seeds (A12) and only p13/p14. |
| R7.4 (appendix I theory), R7.3 (math consistency), all R6.* | WRITE/REBUT, out of scope for experiments. |

---

## 6. Author must decide

1. **A1 — how to describe "3 seeds".** Either (a) fix `run_ldm.py` to apply `args.seed` and re-run
   p11/p12 (~130 GPU-hours, ~22 h at 6 slots), or (b) relabel every ± in every table as
   "3 independent runs of the same configuration (run-to-run variation)" and drop any
   seed-variance or paired-significance language. Option (b) costs nothing but must be stated
   plainly, because R1.12/R5.3/R7.9 explicitly asked for seed variability.
2. **A2 — one model or two.** Either re-run p11/p12/p15/p15b/p16 with `--periodicity 24`, or state
   in the paper that the ablation/lookback studies use the O1-corrected configuration while the
   main and baseline tables do not, and stop describing the p13/p14 `full` row as the main model.
   Note that fixing this would *improve* our main-table numbers by 1.25–2.00%, so leaving it
   unfixed is the conservative direction — but the two tables cannot keep sharing one label.
3. **A3 — authorise a queue for the 8 orphaned cells** (~7 h at 3 slots), or accept 2-seed
   probabilistic cells and 5 permanent holes in the baseline table and label them "n/a (OOM)".
   Also note `/root/exp_all_done.flag` will fire while these are still missing.
4. **A4 — the three degraded Traffic runs.** Re-run them with more memory headroom, or exclude
   them, or footnote that Traffic pl96/pl192 include runs where GAF/RP fell back to
   segmentation. As it stands the Traffic row is partly an ablation reported as the full model.
5. **A5 — commit drift.** Decide whether to re-run the 12 mixed-commit cells (at minimum the four
   p11 ETTh1 cells, where `VE.py` changed the SEG normalisation semantics) or to record the
   per-run commit hashes in the appendix and accept the heterogeneity.
6. **A7 — correct the calibration claim before it is published.** The current "0.81–0.87" is
   wrong at both ends. Use "mean 0.812 across 17 runs, range 0.698–0.873 by cell, still below
   the 0.90 nominal", and disclose that ETTh2 pl192 reaches only 0.698.
7. **A8 — TimesNet pl720 on ETTh1.** Either re-run with a corrected setup or footnote it as a
   diverging run rather than leaving MSE 0.9974 as TimesNet's honest capability, given its
   epoch-1 test loss was 0.5459.

### Must NOT be claimed on the current evidence

- Do **not** claim seed-based variance, mean ± std over random seeds, or statistical significance
  from these runs (A1).
- Do **not** claim "512 lookback is optimal" — it holds on Weather, and sl96 is best on ETTh1 (p19).
- Do **not** claim all three views are individually necessary, or quote p13 percentages as
  established effects: 7 of 12 comparisons are inside the noise and 3 favour removal (A6).
- Do **not** claim the quantile head is "well calibrated" or reaches 0.81–0.87 on all settings;
  the honest statement is 0.698–0.873, mean 0.812, still short of 0.90 (A7).
- Do **not** claim SOTA / superior point accuracy: 1 win in 20 settings (`P16_BASELINE_FINDING.md`,
  independently reconfirmed here).
- Do **not** present the p13/p14 `full` row as the main-table model, or the p16 comparison as
  being against the O1-corrected model (A2).
- Do **not** describe the Traffic main-table row as a clean `full`-model result (A4).
- Do **not** list VisionTS as an equal-budget competitor: 55,808 trainable params on a pretrained
  111.9M-param ImageNet MAE vs our 7.5M from scratch. The existing separate "pretrained transfer
  reference" treatment is correct and should be kept.
- Do **not** cite p01 and p11 as independent confirmations of each other — same command, same
  seed, same checkpoint path (A13).

---

## 7. Reproducing this audit

Read-only, no writes outside this file:

- Run inventory and evidence parsing: 508 dirs under `experiments_runner/runs/`.
- Seed mechanism: `run_ldm.py:19-22` (`fix_seed = 2024`), `run_ldm.py:156` (`--seed`),
  `utils/augmentation.py:334,352` (only consumer), `data_provider/data_loader.py:86,181,284`
  (`augmentation_ratio > 0` gate). Probabilistic sampler: `src/LDM4TS/prob/src/models/LDM4TS_PE.py:302,379,400`.
- Noise floor: compare `p01_{ds}_pl{h}_s1` with `p11_{ds}_pl{h}_s1` (identical commands).
- Silent view fallback: `grep -c "Falling back" experiments_runner/runs/*/stdout.log`.
- Periodicity split: `grep -c periodicity experiments_runner/queue_*.jsonl`.
- Orphaned cells: set-difference of each `queue_*.jsonl` against runs having `mse`.
- Aggregator check: recompute per-cell mean/std from `metrics.json` and diff against
  `aggregated/summary.csv` (270 rows, 0 mismatches).
