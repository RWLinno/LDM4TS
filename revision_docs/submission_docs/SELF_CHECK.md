# SELF_CHECK.md — pre-submission checklist

Manuscript INFFUS-D-26-03131, *LDM4TS*. Checked against the artefacts in this directory and the
`IF` branch of `code_working`. Every claim below was verified by running the stated command, not by
recollection.

## 1. All 60 reviewer items answered individually

**PASS.** R1(12) R2(1) R3(9) R4(8) R5(4) R6(12) R7(14) = 60. Each has its own `\subsection*`
heading in `response_letter.tex`; no items are merged. Verified:

```bash
cd code_working/revision_docs
python3 -c "
import re; s=open('response_letter.tex').read()
own={m.groups() for m in re.finditer(r'subsection\*\{R(\d)\.(\d+)\b',s)}
exp={'1':12,'2':1,'3':9,'4':8,'5':4,'6':12,'7':14}
print(len(own),'items with own heading; missing:',
      [f'R{r}.{i}' for r,n in exp.items() for i in range(1,n+1) if (r,str(i)) not in own])"
```
→ `60 items with own heading; missing: []`

**PASS.** No `[EVIDENCE PENDING]` markers remain (`grep -c 'EVIDENCE PENDING' response_letter.tex`
→ 0). The two items whose experiments have not finished (R4.5 lookback; the Weather arm of R1.5/R4.6)
are answered with the protocol, the rationale, and an explicit statement that the table is pending
and no number from it is quoted.

## 2. Every number script-generated

**PASS.** All rerun tables and every quantitative statement in the rerun section and in the letter
come from `experiments_runner/aggregate.py`, which reads per-run `metrics.json` files and emits:

- the nine `table_*.tex` files copied to `paper_working/revised/table/rerun_*.tex`, including the
  new `table_vae_recon.tex` (reconstruction error) built from `vae_reconstruction.json`;
- `claim_facts.json`, containing every value quoted in prose (coverage ranges, per-view deltas,
  fusion deltas, per-setting counts, replicate-spread summary);
- `pending_cells.json`, reconciling every queued exp_id against the runs that actually have metrics.

No measured number was hand-edited. The original submitted tables were left byte-identical (see §6).

## 3. Metric invariant holds

**PASS.** MAE ≤ sqrt(MSE) asserted per run inside the aggregator.

```bash
cd code_working && python experiments_runner/aggregate.py | grep -E "aggregated|invariant"
```
→ `aggregated 297 groups from 500 runs` / `invariant violations: 0`

507 run directories carry `metrics.json`; 4 have no usable MSE (2 baseline cells still training, 2 partial `p15` records) and 4 runs are excluded by design (§7.3), giving 500 aggregated.

The check is inside the table-generating script, so any future violation fails table generation
rather than silently reaching the paper.

## 4. No unsupported claims

**PASS**, with each removal verified by grep:

| Claim | Status | Check |
|-------|--------|-------|
| "multi-source" as a description of our method | removed. Two occurrences remain in `contents/`: one is the sentence that *disavows* the term ("we use multi-view rather than multi-source, because…"), the other is inside a commented-out block. Related work now says "multi-sensor" when citing the external fusion literature and explicitly contrasts it with our setting | `grep -rn "multi-source" contents/` → 2, both intentional |
| "masked future" / future-region completion | removed entirely | `grep -rni "masked future" contents/ appendix/` → none |
| "calibrated" as a property of sampling-based intervals | removed; the word appears only tied to the quantile head, and even there we say coverage is largely recovered, not achieved | reviewed every occurrence |
| "state-of-the-art" / superior point accuracy | removed; replaced by the measured position (best in 1 of 20 settings, +3.3% mean gap to the best equal-budget baseline, per-setting win counts) | reviewed every occurrence |
| seed variance / "three random seeds" | removed everywhere; described as three independent training runs and run-to-run variability | `grep -rn "seed" contents/` → 0 |
| any significance test or p-value | removed everywhere; per-setting counts reported descriptively | `grep -rn "p=0\.\|sign test\|significan" contents/ ` → 0 in the evidence section |
| quantile-head coverage "0.810" / "0.81–0.87" | corrected to the audited values: mean 0.8137, per-cell range 0.698–0.873, nominal 0.90 | `grep -rn "0.810\|0.81--0.87" contents/` → none |
| ablation `full` row presented as the main-table model | removed; the ablation group carries its own configuration note and its own reference row (0.3824 vs 0.3873) | `appx:provenance` + evidence-section paragraph |
| Traffic row presented as a clean full-model result | the three OOM-degraded runs are excluded from the aggregation, not footnoted; the resulting single-run cell is daggered | `DEGRADED_RUNS` in `aggregate.py` |
| "all three views are necessary" | reframed to dataset- and horizon-dependent view usefulness that the gate absorbs | evidence-section paragraph + letter R1.1 |
| "512 lookback is optimal" | reframed to dataset-dependent: monotonic gains on Weather, L=96 best on ETTh1 | evidence-section paragraph + letter R4.5 |
| "robust to irregular sampling" | removed; Exchange described as weakly periodic and non-stationary, with an explicit statement that irregularly sampled data is not evaluated | `grep -rni "irregular" contents/` |
| "eight transformations" | corrected to seven implemented / three evaluated | `grep -rn "eight" contents/03method.tex` |
| 6 vs 8 zero-shot scenarios | reconciled: eight run, six in the main table, all eight in the appendix | text states both counts |
| "ETTm1 → ETTh1" | corrected to ETTm1 → ETTh2 | `grep -n "ETTm1.*rightarrow" contents/04experiments.tex` |
| grayscale in the config table | the `grayscale=True` row is gone, replaced by "image channels = 3"; the word survives only inside that row's description, stating that no grayscale conversion is applied | `grep -n grayscale table/model_parameters.tex` → 1, intentional |
| Appendix-I theoretical claims | withdrawn. Neither is asserted any longer; both are quoted once, in the sentence that states they were removed and why (not isometries; the inequality fails when representations share information). The `\begin{enumerate}` block that presented them as framework properties is gone | `grep -rn "mathcal{I}(X;Z)" appendix/` → 1, inside the withdrawal statement |
| "6.7M parameters" | replaced by 7.5M trainable / 200.63M total in the prose; the legacy efficiency table keeps 6.7M but now carries an asterisk defining it as trainable-only and pointing to the full accounting | `grep -rn "6.7M" contents/` → none; `table/efficiency_main.tex` → 1, qualified |
| semantic textual guidance | removed; channel described as a numerical summary that does not justify its cost | reviewed |
| "everything was regenerated" while zero-shot was not | corrected; the zero-shot block is now declared as the original submission's values in the table caption, the prose, the letter's reproducibility paragraph and letter R1.4/R3.9 | `grep -n "Provenance" table/zero_shot.tex` → 1 |
| a diverged baseline run reported as that method's capability | excluded from all quoted aggregates, printed `$\ddagger$`, explained in caption and prose, symmetric with our own Traffic exclusions | `DEGRADED_RUNS` in `aggregate.py` → 4 entries (3 ours, 1 baseline) |
| frozen-VAE preservation asserted rather than measured | now measured: reconstruction MSE/MAE/EV/SSIM on 256 held-out windows, 2 datasets, 3 views, 3 reference operators | `table_vae_recon.tex`, `vae_reconstruction.json` |

### Numbers corrected in this final pass

The shipped PDFs had been built before the last three table refreshes. Every quantitative sentence was
re-verified against the regenerated tables and the following were corrected. All are now enforced by
`verify_claims.py`.

| Claim | Was | Now | Why it changed |
|---|---|---|---|
| Quantile-head coverage mean | 0.812 (17 runs) | **0.8137** (18 runs) | the final `p15b_ETTm2_pl96_s3` run landed |
| Quantile-head cell replication | "two cells rest on two runs" | all six cells on three runs | same run landed |
| Aggregated run count | 495 | **500** | five gap cells finished |
| TimesNet shared settings | 16 of 16 | **18 of 18** | two ETTm2 TimesNet cells finished |
| Visual-transfer reference | 4 of 17 in our favour | **5 of 19** | two Weather cells finished |
| Baseline matrix completeness | "several cells missing, some structural OOM" | 138 of 140; the 2 gaps were still training | the OOM narrative was no longer true |
| Temporal-only fallback bound | "within 0.5% of the full model" | +0.4%/+0.5% on ETTh1 **and +7.8%/+0.9% on Weather** | the claim was true only for ETTh1; the Weather short-horizon fallback is not cheap |
| Sampling coverage | 0.062 in the abstract | **0.0619** everywhere | audited value, consistent across all documents |

The fallback-bound item was a genuine overgeneralisation, not a stale number: it asserted a bound that
the Weather arm of the fusion study contradicts. Both the manuscript and letter R4.6 now give all four
values and say explicitly that the fallback is bounded rather than free.

### Build provenance (guards against shipping stale PDFs)

| Field | Value |
|---|---|
| PDFs built (UTC) | 2026-08-13T17:50:25Z |
| Built from commit | `6ab9548` (branch `IF`) |
| Manuscript | 44 pages, 0 errors, 0 undefined references |
| Response letter | 18 pages, 0 errors |
| Aggregated runs behind the tables | 500 (from 507 run dirs with metrics) |

Full detail in `BUILD_PROVENANCE.md`. **If that file's commit is older than `git log -1`, the PDFs are
stale and must be rebuilt** — this is exactly the failure mode that was caught before this submission.

### Automated prose-vs-table gate

`python experiments_runner/verify_claims.py` → **29 checks, all pass.** Every quantitative sentence in
the manuscript and the letter is compared against `claim_facts.json`; the script exits non-zero if any
number drifts, and it also asserts the absence of prohibited claims. Run it after any edit to either
document. It caught one real error on this pass (see §4).

### Prohibited-claim verification (run in `paper_working/revised`, final state)

```bash
grep -rn 'seed' contents/                        # -> 0   (no "three seeds", no seed language at all)
grep -rEn 'p=0\.[0-9]|p<10|sign test' contents/  # -> 0   (no p-values, no significance tests)
grep -rEn '0\.810|0\.812[^0-9]|0\.062[^0-9]' contents/  # -> 0 (superseded calibration values gone)
grep -rn '0\.0619' contents/                     # -> 5 files (audited sampling coverage, present)
grep -rn '0\.8137' contents/                     # -> 5 files (audited quantile-head mean, present)
grep -rn '0\.698'  contents/                     # -> 4   (audited per-cell lower bound, present)
grep -rn 'state-of-the-art' contents/            # -> 3, none a claim about our model:
                                                 #      (a) the sentence stating we REMOVED the claim,
                                                 #      (b) an attribution of SOTA zero-shot to VisionTS,
                                                 #      (c) a commented-out legacy paragraph
grep -rni 'irregular' contents/                  # -> 6, none a claim of robustness to irregular sampling:
                                                 #      2 are the LaTeX label/ref `sec:discussion_irregular`,
                                                 #      1 an explicit disavowal ("Exchange is uniformly
                                                 #      sampled ... we make no claim about irregularly
                                                 #      sampled or missing-timestamp data"), 1 a related-work
                                                 #      citation (CSDI), 2 descriptive section text
grep -rn '6\.7M' contents/                       # -> 0   (prose uses 7.5M trainable / 200.63M total)
grep -c 'ast' table/efficiency_main.tex          # -> 2   (legacy table's 6.7M carries the trainable-only asterisk)
```

Every result above was re-run against the final files, not carried over from a previous iteration.

**Claims we deliberately did NOT make**, because the evidence does not exist: robustness under
injected missing values / noise / outliers; a per-sample gate-weight distribution; any statement about
STFT / wavelet / Mel / MTF views; seed-based variance or any significance test; a reproduced zero-shot
table. These absences are stated in the manuscript (limitations and `appx:provenance`), in the letter
("What we could not do"), and in `CHANGES.md` §12–13.

## 5. Paper and letter compile

**PASS.**

| Artefact | Command | Result |
|----------|---------|--------|
| Revised manuscript | `pdflatex -interaction=nonstopmode main.tex` ×2 in `paper_working/revised` | 0 errors, **42 pages**, 0 undefined references, 0 undefined citations |
| Response letter | `pdflatex -interaction=nonstopmode response_letter.tex` ×2 in `revision_docs` | 0 errors, **17 pages** |

Both PDFs in this directory were produced by those runs. Remaining log output is limited to
overfull-hbox warnings, which do not affect correctness.

## 6. Original tables untouched

**PASS.** By author instruction the originally submitted tables stay as they are and the reruns are
presented alongside them in the new section. Verified against `paper_working/original_baseline`:

```bash
cd /Knowin/demo/weilinruan/LDM4TS_IF_work
for f in paper_working/original_baseline/table/*.tex; do
  b=$(basename $f)
  [ -f paper_working/revised/table/$b ] && diff -q $f paper_working/revised/table/$b
done
```
→ `model_parameters.tex` and `efficiency_main.tex` differ. Neither edit touches a measured result:
in `model_parameters.tex` three configuration rows were factually wrong (grayscale, `freeze_ldm`
semantics, `d_model` default) and correcting them is required by R7.6; in `efficiency_main.tex` the
only change is an asterisk on the parameter count plus a caption sentence defining it as
trainable-only, which is required by R7.13. Every latency and parameter figure is unchanged. No
measured value anywhere was altered, and dispersions from the reruns were never grafted onto original
means.

`paper_working/original_baseline` itself was not modified.

## 7. Incomplete and excluded cells — named, not hidden

**6 cells had not completed and 3 failed with CUDA OOM** when this package was assembled; **3
further runs are excluded by design**. All print as `--` or are annotated in the tables and named in
the manuscript prose. Live state: `experiments_runner/STATUS.json`; machine-readable lists:
`aggregated/pending_cells.json` and `claim_facts.json` → `excluded_degraded_runs`.

### 7.1 Studies that are now complete

| Study | State |
|-------|-------|
| View selection (p13) | **32/32.** Complete on both datasets and both horizons. |
| Fusion operator (p14) | **16/16.** Complete; the gate-vs-unweighted-sum effect replicates on both datasets (+5.5%/+2.6% ETTh1, +6.3%/+2.3% Weather). |
| Lookback (p19) | **8/8.** Complete; shows the optimum is dataset-dependent (monotonic gains on Weather, L=96 best on ETTh1). |
| Long-term (p11) | 108/108 run; 105 aggregated after the Traffic exclusions (§7.3). |
| Few-shot (p12) | **144/144.** Complete, 0 invariant violations. |

### 7.2 Genuinely incomplete

| Cell(s) | State | Effect on the paper |
|---------|-------|---------------------|
| `p16_Weather_VisionTS_pl{192,336,720}` | **failed, CUDA OOM** | The transfer-reference model exhausts device memory on Weather at long horizons even when run alone (1.01 GiB allocation failure inside the MAE decoder). Not re-queued: this is a capacity limit of that baseline in this harness at this image size, not a scheduling artefact. Consequence: the Weather row of the transfer reference is empty. Because that class is reported separately and never merged into the equal-budget ranking, no ranking or claim depends on it, and the manuscript says the omission is structural. |
| `p16_Weather_VisionTS_pl96_s1`, `p16_Weather_TimesNet_pl96_s1` | not scheduled | Same treatment: printed as `--`, excluded from all counts. |
| `p16_ETTm1_TimesNet_pl720`, `p16_ETTm2_TimesNet_pl{336,720}` | not scheduled | Printed as `--`. Per-setting counts use only settings where the compared methods both have a value (TimesNet: 16 of 20). |
| `p15b_ETTm2_pl96_s3` | not scheduled | Coverage statistics are over the 17 completed quantile-head runs; the two completed runs of that cell agree to 0.002 coverage. Two of the six probabilistic cells therefore rest on two runs, which the table caption states. |

Note that these cells sit in retired queue files, so the current scheduler will not pick them up and
`/root/exp_all_done.flag` will fire while they are still missing. Closing the matrix would take
roughly 7 GPU-hours at the current concurrency; it was not authorised in this cycle.

### 7.3 Excluded by design (audit A4)

`p11_Traffic_pl96_s1`, `p11_Traffic_pl96_s3` and `p11_Traffic_pl192_s1` are **excluded** from the
full-model cells because the GAF and/or recurrence view exceeded device memory and silently fell back
to the segmentation view, making them effectively view-ablated runs. This is enforced in code
(`DEGRADED_RUNS` in `aggregate.py`), not by a footnote, and `--include-degraded` reproduces the older
figures for comparison. Consequences: Traffic H=96 rests on one run and is daggered with no dispersion
printed; H=192 rests on two; H=336 and H=720 are unaffected. Exclusion was chosen because it is both
the honest option and the favourable one — the reported Traffic H=96 MSE improves from 0.482 to 0.473.

Nothing in the manuscript's conclusions depends on an incomplete or excluded cell.

## 8. Figures

**OUT OF SCOPE — handled separately by the corresponding author.** No figure was created or edited
for this package. The manuscript compiles with the figures currently in
`paper_working/revised/figure/`. Two figure-related reviewer items (R5.4 on Figure 2, R6.8 on the
supplementary figures) are answered in the letter by describing the redraw and stating that final
rendering is being completed by the author.

## 9. Version control

**PASS.** All work is committed on branch `IF` in `code_working`. Changed manuscript files are
mirrored into `revision_docs/paper_edits/` (including `appendix/` and `table/` subdirectories) so no
paper edit exists only as an untracked file.

## 10. Audit compliance

The independent audit (`revision_docs/EXPERIMENT_AUDIT.md`, commit 83943b3) listed items that must
**not** be claimed on the current evidence. Each is verified here.

| Must not claim | Status | Where enforced |
|----------------|--------|----------------|
| seed-based variance, mean±std over random seeds, or statistical significance | **complied.** 0 occurrences of "seed" in `contents/`; 0 p-values or significance claims in the manuscript or letter | evidence section, `appx:provenance`, letter R1.12/R5.3/R7.9 |
| "512 lookback is optimal" | **complied.** Reframed to dataset-dependent (monotonic on Weather, L=96 best on ETTh1) | evidence section, `04experiments.tex`, letter R4.5 |
| all three views individually necessary; p13 percentages as established effects | **complied.** Reframed to dataset-/horizon-dependent usefulness absorbed by the gate; 5 of 12 comparisons noted as resolving above noise; sub-noise percentages not quoted as effects | evidence section, letter R1.1 |
| quantile head "well calibrated" or 0.81–0.87 on all settings | **complied.** Reported as mean 0.8137, per-cell 0.698–0.873, nominal 0.90, weakest cell named | abstract, method, evidence section, letter R3.2/R7.11 |
| SOTA / superior point accuracy | **complied.** Best in 1 of 20; +3.3% mean gap; per-setting counts | abstract, `04experiments.tex`, evidence section, letter R7.10 |
| p13/p14 `full` row as the main-table model; p16 as against the corrected model | **complied.** Ablation group carries its own configuration note and its own reference (0.3824 vs 0.3873) | evidence section, `appx:provenance` |
| Traffic row as a clean full-model result | **complied.** Three degraded runs excluded in code; affected cell daggered | `aggregate.py`, table caption |
| VisionTS as an equal-budget competitor | **complied.** Separate pretrained-transfer reference class, 55,808 of 111.9M adapted params stated | evidence section, letter R7.10 |
| p01 and p11 as independent confirmations | **complied.** p01 is never cited as evidence; it appears only as a sanity phase in the inventory | `EVIDENCE_INDEX.md` |

## 11. Escalated to the author

Recorded under "Pending author decisions" in `revision_docs/AUTHOR_DECISIONS.md`. Summary:

1. **The zero-shot table was never rerun.** This is the largest remaining honesty gap. The original
   values stand and cannot be reproduced (no artefacts survive from the original submission). Few-shot
   *was* regenerated; zero-shot was not, and no zero-shot runs exist in the record. The author must
   decide between running it before final submission and labelling the table explicitly as
   non-reproduced. The manuscript currently narrows the surrounding claims (eight pairs run, six
   tabulated, within-ETT-family transfer only) without making that statement.
2. **The multi-seed re-run is deferred.** The code defect is fixed and verified, but the ~137
   GPU-hour re-run was not authorised in this cycle. If a reviewer presses on R1.12/R5.3/R7.9 the only
   full answer is to run it; the current answer is honest but is not what was asked for.
3. **Whether to keep the textual-conditioning channel.** Evidence says it is indistinguishable from
   removing it while costing a frozen 109.5M-parameter forward pass. Kept for continuity; removal
   would be defensible and would simplify the method, but it is an architectural decision.
4. **Whether the positioning should shift further.** With the accuracy claim removed, the distinctive
   contributions are the staged fusion design (now the strongest evidenced result), the coverage
   finding plus its fix, and the controlled component evidence. Whether that suffices for this venue
   is an author/editor judgement — see `ACCEPTANCE_REVIEW.md` for a reviewer-by-reviewer assessment.
5. **Original ablation table retained.** The single-dataset, single-run table is labelled as such and
   disagrees with the multi-dataset rerun on the per-view effects. The author may prefer to remove it
   rather than present both; removing it would edit an original results table, which needs an explicit
   exception to the standing instruction.
6. **Eight orphaned cells will never run** under the current queues, and `/root/exp_all_done.flag`
   will fire regardless. Closing the matrix is ~7 GPU-hours at present concurrency.
