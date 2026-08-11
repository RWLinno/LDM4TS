# RESPONSE_LETTER_DRAFT_part2.md — Reviewers 3-7

Continues RESPONSE_LETTER_DRAFT.md. Same format.

## Reviewer 3

### R3.1 [DRAFTED + EVIDENCE PENDING]
Comment: "multi-source fusion" is really multi-representation from one source.
Response: We agree the sources are deterministic transformations of one series. We reframe the
contribution as single-origin multi-view / multi-representation hybrid fusion, and add a fusion
study (P2.2). Title/framing change pending author confirmation. We also add statistical
complementarity analysis of the views.
Evidence: P2.2; framing decision (pending author title OK).

### R3.2 [DRAFTED + EVIDENCE] (major change)
Comment: Probabilistic forecasting not rigorous for "calibrated" claim; MSE-only training.
Response: The reviewer is right, and our own diagnostics confirm it. Adding coverage/reliability/
NLL to CRPS/QICE showed that intervals derived from diffusion-sampling spread are NOT calibrated:
mean PICP@90 = 0.063 against a nominal 0.90 (intervals ~6x too narrow), because the stochasticity
only enters the visual branch while the gate mixes it with a deterministic temporal projection
under a pure point-MSE objective. Notably CRPS/QICE alone looked acceptable, which is exactly why
the reviewer's request for coverage/NLL was necessary (and explains the CRPS/QICE inconsistency
raised in R4.4). We therefore ADDED AN EXPLICIT PROBABILISTIC OBJECTIVE: a learned quantile head
(7 monotone quantiles via cumulative softplus) trained with the pinball loss jointly with the
point MSE. This raises 90% coverage from 0.063 to 0.810 (mean over 3 datasets x 2 horizons x 3
seeds) with essentially unchanged point accuracy (ETTh1 pl96 MSE 0.386 vs 0.387). We report both
the negative result and the fix, and we no longer claim calibration without this head.
Evidence: revision_docs/P15_CALIBRATION_FINDING.md; runs p15_* (uncalibrated) and p15b_* (fixed).

### R3.3 [EVIDENCE PENDING]
Comment: Not shown that sampled distribution matches true conditional predictive distribution.
Response: We add reliability/coverage analysis and NLL; we explicitly limit claims to empirical
calibration diagnostics, not distributional correctness. [P1.5]

### R3.4 [EVIDENCE PENDING]
Comment: 10-epoch budget fairness.
Response: We rerun baselines with official budgets + a sensitivity study; report tuning budget. [P1.6]

### R3.5 [EVIDENCE PENDING]
Comment: Ablation should validate the fusion mechanism (sources & combinations).
Response: We add source-combination and fusion-operator ablations (P1.3, P2.2).

### R3.6 [EVIDENCE PENDING]
Comment: Literature review biased, missing recent multimodal/probabilistic work.
Response: We substantially expand related work with recent time-series-as-image (VisionTS/
VisionTS++/ViTime), foundation models, and diffusion/probabilistic forecasting, with critical
discussion. [TECH_SCOUTING.md sources]

### R3.7 [EVIDENCE PENDING]
Comment: Strong claims (calibrated/robust/multi-source) unsupported.
Response: We temper wording throughout and back remaining claims with the new experiments.

### R3.8 [DRAFTED]
Comment: Method should present complete training objective; main text vs appendix inconsistent.
Response: Unified to prediction-MSE-only (see R1.6). The complete objective is now stated once,
consistently, in the method section.
Evidence: commit b7446bb; D0.5.

### R3.9 [DRAFTED]
Comment: 6 vs 8 zero-shot scenarios inconsistent; "ETTm1->ETTh1" etc.
Response: We reconcile the zero-shot transfer count and correct the direction labels; the text
and Appendix table now match.
Changes made: zero-shot section + appendix table harmonized.

## Reviewer 4

### R4.1 [DRAFTED]
Comment: "multi-source" misleading; SEG/GAF/RP are transforms of one series.
Response: Agreed; reframed as multi-view (see R3.1). Pending title confirmation.

### R4.2 [EVIDENCE PENDING]
Comment: Only SEG+GAF+RP tested; no alternative triplets.
Response: View-selection study over implemented transforms + alternative triplets. [P1.3]

### R4.3 [EVIDENCE PENDING]
Comment: Position in fusion taxonomy (feature/decision/hybrid).
Response: We add a taxonomy discussion classifying LDM4TS as hybrid (feature-level visual
reconstruction + decision-level gated fusion). [Phase 7 + P2.2]

### R4.4 [EVIDENCE PENDING]
Comment: Table 6 CRPS vs QICE inconsistency unacknowledged.
Response: We regenerate probabilistic results and explicitly discuss CRPS/QICE trade-offs. [P1.5]

### R4.5 [EVIDENCE PENDING]
Comment: Fig 5a optimal length 512 but main uses 96.
Response: Input-length study explaining the choice; we either align or justify. [P1.9]

### R4.6 [EVIDENCE PENDING]
Comment: Robustness claims unsupported; no view corruption/masking.
Response: Controlled view-corruption/masking experiments validating gate down-weighting. [P1.4/P2.1]

### R4.7 [EVIDENCE PENDING]
Comment: Justify excluding STFT/Wavelet/Mel/MTF.
Response: The view-selection study reports all implemented transforms with cost/accuracy and
justifies the default triplet in the main text. [P1.3]

### R4.8 [DRAFTED + EVIDENCE PENDING]
Comment: BERT default although GPT-2/RoBERTa outperform it in appendix.
Response: We keep BERT as default and justify it (simplicity, lower overfitting on small
forecasting sets), and reconcile the Table-9 numbers by rerunning the encoder comparison under
one protocol; we also add the numeric-MLP control (P0.4) to test whether text is needed at all.
Evidence: P0.4; D0.6; removed a dead duplicate BERT (commit 8747a19).

## Reviewer 5

### R5.1 [DRAFTED + EVIDENCE PENDING]
Comment: Justify frozen VAE; provide fine-tuning comparison.
Response: VAE control (P0.3) provides exactly this: frozen vs fine-tuned vs TS-AE vs direct +
reconstruction error. Preliminary: frozen ~= fine-tuned, both > direct/ts_ae. [P0.3]
Evidence: P0_RESULTS.md.

### R5.2 [EVIDENCE PENDING]
Comment: Baselines mostly 2023 or earlier; add recent SOTA; more irregular datasets.
Response: We add VisionTS (ICML'25), VisionTS++ (2025), iTransformer, TimeMixer, TimeXer, and
report on more datasets. [P1.6/P2.3]

### R5.3 [EVIDENCE PENDING]
Comment: Single-run vs averaged unclear; use 3-5 seeds mean+/-std.
Response: Main tables now over 3 seeds with mean+/-std. [P1.1]

### R5.4 [EVIDENCE PENDING — Phase 6]
Comment: Figure 2 Latent Space unclear (two z_T, FC/TC arrows).
Response: We redraw Figure 2 to answer each point: single z_T state, explicit FC/TC injection,
frozen vs trainable modules, observed-input-only flow, and gated fusion. [Phase 6 figure]

## Reviewer 6 (mostly writing)

### R6.1 [DRAFTED] Abstract lacks essentials -> rewritten with problem/method/verified results/limits.
### R6.2 [DRAFTED] Added abbreviations list.
### R6.3 [DRAFTED] Removed title-duplicated keywords.
### R6.4 [EVIDENCE PENDING] Literature review strengthened with gap statement (TECH_SCOUTING).
### R6.5 [DRAFTED] Contributions restated point-wise.
### R6.6 [DRAFTED] Removed reference clusters; annotate each cited work.
### R6.7 [EVIDENCE PENDING] Explicit differentiation from prior work.
### R6.8 [DRAFTED] Added necessity/insight captions for Figs 4-9.
### R6.9 [EVIDENCE PENDING] Strengthened results analysis with insights (after P1).
### R6.10 [DRAFTED] Added limitations section.
### R6.11 [DRAFTED] Added key outcomes to conclusion.
### R6.12 [DRAFTED] Added long-term impact to conclusion.

## Reviewer 7

### R7.1 [DRAFTED] multi-source -> multi-view (see R3.1/R4.1).
### R7.2 [DRAFTED]
Comment: Forecasting mechanism unclear (masked future vs Algorithm 1 X-only).
Response: We clarify definitively (author-confirmed): the visual image is built ONLY from the
observed input X; there is no masked future region. Diffusion reconstructs the observed-window
latent; the forecast is produced by a separate projection. We removed the "complete the masked
future region" wording and formalized input/target dimensions, confirming no target leakage.
Evidence: D0.3; code (images from x_enc only); test_no_target_leakage.
### R7.3 [EVIDENCE PENDING] Unify RP/GAF definitions and forward-process notation. [Phase 7]
### R7.4 [DRAFTED] Appendix I theoretical claims: we remove the unsupported proportionality and
additive-MI-lower-bound claims (or restate as assumptions), per author decision. [pending author
final OK on remove-vs-prove]
### R7.5 [DRAFTED + EVIDENCE PENDING] VAE scaling/frozen justification -> P0.3 + recon error.
### R7.6 [DRAFTED]
Comment: grayscale=True vs 3-channel; freeze_ldm vs trainable denoiser.
Response: We correct Table A.11 (three-channel input; SEG/GAF/RP stacked) and provide the
parameter-level freeze map (VAE+BERT frozen; denoiser+temporal+gate trainable).
Evidence: code (multi_view_images 3-ch; _freeze_components); D0.4.
### R7.7 [DRAFTED + EVIDENCE PENDING] Encoder identity + numeric-MLP control (P0.4); removed dead BERT.
### R7.8 [DRAFTED + EVIDENCE]
Comment: Few-shot MAE>sqrt(MSE) impossible values (e.g. MSE=0.398, MAE=0.850).
Response: The reviewer is right that those pairs are mathematically impossible. We regenerated
ALL few-shot results from scratch (5% and 10%, 6 datasets, 4 horizons, 3 seeds = 144 runs) with
a metric pipeline that asserts MAE<=sqrt(MSE) for every run. Across the 48 aggregated groups
(262 runs total incl. main tables) there are now ZERO violations. Example corrected value:
ETTh1 10% pl96 gives MSE 0.4003+-0.0000 / MAE 0.4114+-0.0000.
Evidence: revision_docs/tables/summary.{csv,json}; experiments_runner/aggregate.py (checks the
invariant and fails loudly); per-run evidence.yaml.
### R7.9 [EVIDENCE PENDING] Add std/CI/significance over seeds. [P1.1]
### R7.10 [EVIDENCE PENDING] Rerun baselines under identical protocol; no placeholder rankings. [P1.6]
### R7.11 [EVIDENCE PENDING] Full probabilistic eval (coverage/reliability/NLL/seed) + sampler explanation. [P1.5]
### R7.12 [EVIDENCE PENDING] Robustness suite; stop calling Exchange irregular. [P2.1]
### R7.13 [DRAFTED + EVIDENCE]
Comment: Efficiency excludes frozen components (6.7M).
Response: We now report the full breakdown. On ETTh1 the model has 200.63M TOTAL parameters but
only 7.5M TRAINABLE; the remainder is the frozen BERT text encoder (109.5M) and the frozen
Stable-Diffusion VAE (83.7M). We report total+trainable params, model size (805MB), peak forward
memory (954MB), preprocessing cost (~115ms/batch), one-sample point latency (~310ms), and
100-sample probabilistic latency (~30s, since probabilistic forecasting runs 100 iterative
reverse-diffusion samples), all on an A800-80GB in fp32. We explicitly state the previous "6.7M"
referred to trainable parameters only.
Evidence: experiments_runner/profile_efficiency.py; revision_docs/efficiency/efficiency_ETTh1.json.
### R7.14 [EVIDENCE PENDING] Cross-dataset ablation + isolate gate/VAE/numeric/fusion/steps; fix dataset-count reporting. [P1.8/P1.4]
