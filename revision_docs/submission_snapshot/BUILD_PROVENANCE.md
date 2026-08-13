# Build provenance

| Artefact | Pages | Errors | Undefined refs |
|---|---|---|---|
| LDM4TS_revised_manuscript.pdf | 44 | 0 | 0 |
| LDM4TS_response_to_reviewers.pdf | 18 | 0 | 0 |

- Built (UTC): 2026-08-13T17:39:44Z
- Source commit: `b3d953c`
- Aggregated runs behind the tables: 500 usable (507 with metrics; 4 cells pending, 3 excluded by the
  documented hygiene rules).
- Verified before build: prose figures match `experiments_runner/aggregated/claim_facts.json`
  (sampling PICP@90 mean 0.0619; quantile-head PICP@90 mean 0.8137, per-cell range 0.6975-0.8729).
- Prohibited-claim greps: "three seeds" 0, "three random seeds" 0, "p-value" 0. Remaining matches for
  "significance" / "state-of-the-art" / "irregular sampling" were inspected individually and are all
  disclaimers, descriptions of baselines, or commented-out text.

Regenerate with: `python experiments_runner/aggregate.py` then `pdflatex` x3 (+bibtex) in
`paper_working/revised`, and `pdflatex` x2 in `code_working/revision_docs`.
