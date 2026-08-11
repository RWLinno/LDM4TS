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

Implication of D5.1: this is a METHOD CHANGE (new loss term / head), so it requires
(a) implementation, (b) re-running the probabilistic suite, and (c) verifying calibration
improves (PICP@90 -> ~0.90). The point-forecast tables stay valid because the probabilistic
head is additive/optional; if the joint objective changes point accuracy we must re-run the
main tables too and will report both. Tracked as P1.5b.
