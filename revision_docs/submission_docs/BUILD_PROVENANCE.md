# Build provenance

Purpose: make PDF staleness detectable. If the PDFs are older than the tables or the source commit,
this file will disagree with `git log` and with `experiments_runner/aggregated/claim_facts.json`.

| Artefact | Pages | Errors | Undefined refs |
|---|---|---|---|
| `LDM4TS_revised_manuscript.pdf` | 44 | 0 | 0 |
| `LDM4TS_response_to_reviewers.pdf` | 18 | 0 | 0 |

- **Built (UTC):** 2026-08-13T17:50:25Z
- **Source commit:** `6ab9548` (full: `6ab9548e01bfb036a07b72111395a50102848fb0`), branch `IF`
- **Note on the hash:** this is the commit whose *sources* produced the PDFs. The commit that
  records this file is necessarily one later (`0d0109a`), since a commit cannot contain its own
  hash. To check for staleness, compare the PDF mtime and this timestamp against the last commit
  that touched `paper_working/revised/` or `revision_docs/response_letter.tex`.
- **Evidence behind the tables:** 500 aggregated runs from 507 run directories with `metrics.json`.
  Of the remainder: 4 cells have no usable MSE (2 baseline cells still training, 2 partial `p15`
  records) and 4 runs are excluded by the documented hygiene rules (3 of ours where a visual view
  fell back to segmentation under memory pressure; 1 baseline run that diverged).
- **Metric invariant:** 0 violations of MAE ≤ sqrt(MSE) across all aggregated runs.

## Verified before this build

`python experiments_runner/verify_claims.py` → **29 checks, all pass.** This compares every
quantitative sentence in the manuscript and the response letter against
`experiments_runner/aggregated/claim_facts.json`, and fails the build if any number drifts. It
covers the calibration figures (sampling PICP@90 mean **0.0619**; quantile-head PICP@90 mean
**0.8137**, per-cell range **0.6975–0.8729**, 18 runs), the run count, the per-view and
fusion-operator deltas, the lookback deltas, the per-setting baseline counts, and the
reconstruction-error figures. It also asserts the absence of prohibited claims.

## Prohibited-claim greps (run in `paper_working/revised`, this build)

| Check | Count | Interpretation |
|---|---|---|
| `grep -rn 'seed' contents/` | **0** | no "three seeds", no seed language anywhere |
| `grep -rEn 'p=0\.[0-9]\|p<10\|sign test\|significantly' contents/` | **0** | no p-values, no significance claims |
| `grep -rEn '0\.810\|0\.812[^0-9]\|0\.062[^0-9]' contents/` | **0** | superseded calibration values gone |
| `grep -rn '0\.0619' contents/` | 5 files | audited sampling coverage, present |
| `grep -rn '0\.8137' contents/` | 5 files | audited quantile-head mean, present |
| `grep -rn '0\.698' contents/` | 4 | audited per-cell lower bound, present |
| `grep -rn '6\.7M' contents/` | **0** | prose uses 7.5M trainable / 200.63M total |
| `grep -rn 'state-of-the-art' contents/` | 3 | none a claim about our model: the sentence stating we removed the claim, an attribution to a baseline, and a commented-out legacy paragraph |
| `grep -rni 'irregular' contents/` | 6 | none a robustness claim: 2 are the LaTeX label/ref `sec:discussion_irregular`, 1 an explicit disavowal ("Exchange is uniformly sampled … we make no claim about irregularly sampled or missing-timestamp data"), 1 a related-work citation, 2 descriptive section text |

## Reproduce

```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate LDM4TS
cd /Knowin/demo/weilinruan/LDM4TS_IF_work/code_working
python experiments_runner/aggregate.py          # regenerate every table + claim_facts.json
python experiments_runner/verify_claims.py       # gate: prose must match the tables
cd ../paper_working/revised   && pdflatex -interaction=nonstopmode main.tex           # x2
cd ../../code_working/revision_docs && pdflatex -interaction=nonstopmode response_letter.tex  # x2
```
