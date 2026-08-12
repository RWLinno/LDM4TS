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

- the eight `table_*.tex` files copied to `paper_working/revised/table/rerun_*.tex`;
- `claim_facts.json`, containing every value quoted in prose (coverage ranges, per-view deltas,
  fusion deltas, sign tests, seed-std summary);
- `pending_cells.json`, reconciling every queued exp_id against the runs that actually have metrics.

No measured number was hand-edited. The original submitted tables were left byte-identical (see §6).

## 3. Metric invariant holds

**PASS.** MAE ≤ sqrt(MSE) asserted per run inside the aggregator.

```bash
cd code_working && python experiments_runner/aggregate.py | grep -E "aggregated|invariant"
```
→ `aggregated 277 groups from 482 runs` / `invariant violations: 0`

The check is inside the table-generating script, so any future violation fails table generation
rather than silently reaching the paper.

## 4. No unsupported claims

**PASS**, with each removal verified by grep:

| Claim | Status | Check |
|-------|--------|-------|
| "multi-source" as a description of our method | removed. Two occurrences remain in `contents/`: one is the sentence that *disavows* the term ("we use multi-view rather than multi-source, because…"), the other is inside a commented-out block. Related work now says "multi-sensor" when citing the external fusion literature and explicitly contrasts it with our setting | `grep -rn "multi-source" contents/` → 2, both intentional |
| "masked future" / future-region completion | removed entirely | `grep -rni "masked future" contents/ appendix/` → none |
| "calibrated" as a property of sampling-based intervals | removed; the word appears only tied to the quantile head, and even there we say coverage is largely recovered, not achieved | reviewed every occurrence |
| "state-of-the-art" / superior point accuracy | removed; replaced by the measured position (1/20 wins, +3.3% mean gap, paired sign tests) | reviewed every occurrence |
| "robust to irregular sampling" | removed; Exchange described as weakly periodic and non-stationary, with an explicit statement that irregularly sampled data is not evaluated | `grep -rni "irregular" contents/` |
| "eight transformations" | corrected to seven implemented / three evaluated | `grep -rn "eight" contents/03method.tex` |
| 6 vs 8 zero-shot scenarios | reconciled: eight run, six in the main table, all eight in the appendix | text states both counts |
| "ETTm1 → ETTh1" | corrected to ETTm1 → ETTh2 | `grep -n "ETTm1.*rightarrow" contents/04experiments.tex` |
| grayscale in the config table | the `grayscale=True` row is gone, replaced by "image channels = 3"; the word survives only inside that row's description, stating that no grayscale conversion is applied | `grep -n grayscale table/model_parameters.tex` → 1, intentional |
| Appendix-I theoretical claims | withdrawn. Neither is asserted any longer; both are quoted once, in the sentence that states they were removed and why (not isometries; the inequality fails when representations share information). The `\begin{enumerate}` block that presented them as framework properties is gone | `grep -rn "mathcal{I}(X;Z)" appendix/` → 1, inside the withdrawal statement |
| "6.7M parameters" | replaced by 7.5M trainable / 200.63M total | `grep -rn "6.7M" contents/` → none |
| semantic textual guidance | removed; channel described as a numerical summary that does not justify its cost | reviewed |

**Claims we deliberately did NOT make**, because the experiments do not exist: robustness under
injected missing values / noise / outliers; a per-sample gate-weight distribution; any statement about
STFT / wavelet / Mel / MTF views; any lookback conclusion. These absences are stated in the manuscript
(limitations), in the letter ("What we could not do"), and in `CHANGES.md` §12.

## 5. Paper and letter compile

**PASS.**

| Artefact | Command | Result |
|----------|---------|--------|
| Revised manuscript | `pdflatex -interaction=nonstopmode main.tex` ×2 in `paper_working/revised` | 0 errors, **42 pages**, 0 undefined references, 0 undefined citations |
| Response letter | `pdflatex -interaction=nonstopmode response_letter.tex` ×2 in `revision_docs` | 0 errors, **16 pages** |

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
→ only `model_parameters.tex` differs. That file is a configuration table, not a results table, and
the three edited rows were factually wrong (grayscale, freeze_ldm semantics, d_model default);
correcting them is required by R7.6. No measured value anywhere was altered. Rerun std values were
never grafted onto original means.

`paper_working/original_baseline` itself was not modified.

## 7. Pending cells — named, not hidden

**24 queued runs had not completed** when this package was assembled. All are printed as `--` in the
tables and named in the manuscript prose. Live state: `experiments_runner/STATUS.json`; machine-readable
list: `experiments_runner/aggregated/pending_cells.json`.

| Group | Count | Effect on the paper |
|-------|-------|---------------------|
| `p14_Weather_*` (fusion operator) | 6 of 8 | The operator comparison is complete for ETTh1 and stated for ETTh1 only. Two Weather cells landed and support one additional observation (the visual branch alone is 24.0% worse on Weather at H=192 versus 65% on ETTh1, i.e. the branch asymmetry is dataset-dependent). |
| `p19_*` (lookback, 2 datasets × 4 lengths) | 8 | Table conditionally omitted via `\IfFileExists`; **no number from it is quoted anywhere**. The paragraph states the protocol and the rationale for L=96. |
| `p16_*` (9 baseline cells, mostly transfer-reference and TimesNet long-horizon, rerunning after OOM) | 9 | Printed as `--`. Win counts and sign tests are computed only over settings where every compared method has a value; the caveat is stated in the text. |
| `p15b_ETTm2_pl96_s3` | 1 | Coverage statistics are over the 17 completed quantile-head runs; the two completed seeds of that cell agree to 0.002 coverage. |

Nothing in the manuscript's conclusions depends on a pending cell. When these land, re-run
`aggregate.py`, copy the tables, and update the two paragraphs that mention pending cells; the
lookback table will then be included automatically by `\IfFileExists`.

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

## 10. Escalated to the author

Recorded under "Pending author decisions" in `revision_docs/AUTHOR_DECISIONS.md`. Summary:

1. **Zero-shot and few-shot tables were not rerun.** The original values remain and cannot be
   reproduced (no artefacts). Few-shot *was* regenerated; zero-shot was not. The author should decide
   whether to rerun zero-shot before final submission or to label the original table as
   non-reproduced.
2. **Whether to keep the textual-conditioning channel at all.** Evidence says it is
   indistinguishable from removing it while costing a frozen 109.5M-parameter forward pass. We kept
   it for continuity with the submitted version; removing it would be defensible and would simplify
   the method, but it is an architectural decision.
3. **Whether the paper's positioning should shift further.** With the accuracy claim removed, the
   remaining distinctive contributions are the staged fusion design, the coverage finding plus fix,
   and the controlled component evidence. Whether that is a strong enough claim set for Information
   Fusion is an author/editor judgement.
4. **Original ablation table retained.** The single-dataset, single-seed table is now labelled as such
   and disagrees with the multi-dataset rerun on the per-view effects. The author may prefer to remove
   it rather than present both.
