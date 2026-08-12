# AUTHOR_DECISIONS.md

Running log of every consequential author confirmation. Reconstructed 2026-08-04 after a
workspace data-loss event (now git-tracked). Content preserved from the session record.

## Batch 1 (asked and answered 2026-08-04)

| ID | Question (short) | Status | Author answer | Affected | Follow-up |
|----|------------------|--------|---------------|----------|-----------|
| D0.1 | GPU/compute budget; GPU 0 shared? | CONFIRMED | Both A800 usable; GPU 0 remaining memory may be shared. | EXPERIMENT_PLAN | Assume 2 GPUs; keep GPU 0 headroom. |
| D0.2 | Locations of datasets/ckpt/raw preds/logs | CONFIRMED | Only raw data exists; NO checkpoints, NO raw predictions. Retrain from scratch. | data_provider, experiments | All manuscript numbers UNVERIFIED; reproduce every table. |
| D0.2b | Dataset acquisition (Google Drive unreachable) | RESOLVED (confirm mirror) | Google Drive blocked on server; downloaded equivalent datasets from official HF mirror thuml/Time-Series-Library. | datasets_raw, code_working/dataset | FOLLOW-UP: author confirm HF mirror preprocessing matches original snapshot before final tables. |
| D0.3 | X-only vs X+masked-Y data flow | CONFIRMED (A) | X-only framing. Fix single main-text sentence (03method.tex:41) to match code + Alg 1. No re-run. | 03method.tex, Figure 2, model.py | Method = observed-window visual reconstruction + separate projection to Y. Answers R7.2. |
| D0.4 | Intended full config (TC/FC/VAE/U-Net/proj/gate) | CONFIRMED (A) | full = TC+FC BOTH active. Fix mutually-exclusive branch. Denoiser (U-Net) fully trainable. | model.py | Answers R1.7/R7.6. denoiser gradient via prediction MSE (see note). |
| D0.5 | Training objective + loss weights | CONFIRMED (A) | Prediction MSE only. Delete joint-loss narrative; remove dead aux-loss code. | 03method.tex, E_Pseudo.tex, model.py, exp_*.py | Answers R1.6/R3.8. No lambda weights. |
| D0.6 | Text encoder + HF token | CONFIRMED (A) | Keep BERT-base-uncased default; add justification; remove unused 2nd BERT. Fresh HF token PROVIDED+VERIFIED (rwlinno, write access, may upload public checkpoints). | model.py, Discussion4TextualFeature.tex, .secrets.env | Answers R4.8/R7.7. Add numeric-MLP control (P0.4). Token in .secrets.env. |
| Phase3 | Authorization to start code repair + smoke tests | CONFIRMED (A) | Authorized. Fix pure bugs (independent commits) + smoke tests + tiny-data validation. NO conclusions yet. | code_working | Completed (see PHASE3_REPORT). |

Note on D0.4+D0.5 interaction: denoiser fully trainable (D0.4) but NO separate diffusion loss
(D0.5). The denoiser receives gradient ONLY through the visual branch -> output_head -> final
prediction MSE. Self-consistent: the diffusion machinery is an architectural feature-extractor
trained end-to-end by the forecasting loss. Must be stated in revised method + response letter.

## Confirmed decisions summary

- Legacy tables have NO reproducible artifacts (D0.2): treat all numbers UNVERIFIED, regenerate.
- New HF token valid with write access (D0.6): author authorizes uploading PUBLIC checkpoints
  to HF under rwlinno (still no code release / repo changes without per-action authorization).
- Method is X-only (D0.3), objective is prediction-MSE-only (D0.5), full=TC+FC with trainable
  denoiser (D0.4), BERT default kept (D0.6).

## Batch 2 (Phase 4, answered 2026-08-04)

| ID | Question | Answer | Note |
|----|----------|--------|------|
| D4.1 | Experiment queue | CONFIRMED | Approve full P0->P1 queue. Begin Phase 5. |
| D4.2 | Seed count for main tables | CONFIRMED | 3 seeds (mean+/-std + paired tests on 3). |
| D4.3 | P2 scope | CONFIRMED | ALL P2 in scope (robustness + fusion taxonomy + TS-FM zero-shot + ViTime), budget permitting. |
| D4.4 | New baselines | CONFIRMED | Adopt all: VisionTS, VisionTS++ (point+prob), iTransformer, TimeMixer, TimeXer; RERUN NsDiff (metric-orientation caveat) + vendored prob baselines. |
| D4.5 | Dataset mirror | CONFIRMED | Accept HF thuml/Time-Series-Library mirror for final tables. |

## Batch 3 (2026-08-11) — after the calibration finding

| ID | Question | Answer | Note |
|----|----------|--------|------|
| D5.1 | Probabilistic claim: downgrade vs fix model | CONFIRMED (B) | FIX THE MODEL: add an explicit probabilistic objective (quantile / CRPS loss or variance head), then re-run the probabilistic suite to obtain genuine calibration. Do NOT merely downgrade the claim. |
| D5.2 | Title/framing multi-source -> multi-view | CONFIRMED (A) | Change to single-origin multi-view wording, e.g. "Multi-View Conditional Fusion via Latent Diffusion for Time Series Forecasting". Answers R3.1/R4.1/R7.1 and matches D0.3 (X-only). |

## PENDING — author decisions required before final submission (raised 2026-08-13)

These are judgement calls I deliberately did not make. Each is recorded with what the evidence says,
what I did as a provisional default, and what the author must decide.

| ID | Question | Evidence | Provisional default | Decision needed |
|----|----------|----------|---------------------|-----------------|
| D6.1 | The zero-shot table was never rerun. | Few-shot WAS regenerated (144 runs, invariant clean). Zero-shot was not: no zero-shot runs exist in `experiments_runner/runs`. Per D0.2 the original values have no reproducible artifacts, so they are UNVERIFIED like the rest. | The original zero-shot table is kept as submitted and the text now qualifies the claim (eight pairs, six shown, within-ETT-family transfer only). No rerun claim is made. | Rerun zero-shot before final submission (needs new queue + GPU time), or accept an explicit statement in the paper that this table was not reproduced? I did not add such a statement because it may be a bigger admission than the author wants; currently the table simply stands as submitted. **This is the largest remaining honesty gap.** |
| D6.2 | Should the textual-conditioning channel be removed from the method entirely? | P0.4: BERT / numeric-text / numeric-MLP / none are statistically indistinguishable on ETTh1 (0.3840–0.3889) and BERT is marginally the WEAKEST. It costs a frozen 109.5M-parameter forward pass and per-window prompt construction. | Kept, described as an optional compact numerical summary that does not justify its cost. | Keep for continuity with the submitted version, or delete it and simplify the method? Deletion is defensible on the evidence but changes the architecture and Figure 2, and a reviewer could read it either way (responsive vs. gutting the contribution). |
| D6.3 | Is the remaining claim set strong enough for Information Fusion? | With SOTA accuracy removed (1/20 wins, +3.3% mean gap) the distinctive contributions are: the staged fusion design, the coverage negative-result-plus-fix, and the controlled component evidence. | Paper is written around exactly those three. | Author/editor judgement. If a stronger claim is needed, the only honest route is further model improvement and re-measurement (O5 multiscale mixing remains untried), not rewording. |
| D6.4 | Keep or drop the original single-dataset ablation table? | It is Weather-only, single-seed, and its per-view percentages (5.78/5.47/7.60) disagree with the multi-dataset, three-seed rerun. | Kept, explicitly labelled single-dataset/single-seed, with the text stating that the rerun supersedes it where they disagree. | Presenting both is transparent but invites the question of why the old numbers differ. Removing it is cleaner but edits an original results table, which the author's standing instruction forbids. Needs an explicit exception if removal is wanted. |
| D6.5 | Robustness suite and gate-distribution figure were not run. | No corruption/noise/missing-value runs exist. Gate behaviour is established indirectly (branch isolation, fusion operator). | Robustness claims narrowed to what the existing experiments support; absence stated in the paper, the letter and CHANGES.md. | Accept the narrowed claim, or authorise the corruption suite (new code + GPU time) to answer R4.6/R7.12 directly? |

Note on D6.1: I did not "fix" this by writing a caveat into the paper, because choosing between
"rerun it" and "publicly label a results table as non-reproduced" is exactly the kind of
honesty-versus-presentation tradeoff reserved for the author.

Implication of D5.1: this is a METHOD CHANGE (new loss term / head), so it requires
(a) implementation, (b) re-running the probabilistic suite, and (c) verifying calibration
improves (PICP@90 -> ~0.90). The point-forecast tables stay valid because the probabilistic
head is additive/optional; if the joint objective changes point accuracy we must re-run the
main tables too and will report both. Tracked as P1.5b.
