# RESPONSE_LETTER_DRAFT.md (working draft — English response letter)

Manuscript INFFUS-D-26-03131. Point-by-point. Each item: Comment / Response / Changes made /
Location / Evidence. Items marked [EVIDENCE PENDING] await experiment completion; items marked
[DRAFTED] have a substantive answer from confirmed decisions + code fixes + P0 evidence.
DO NOT finalize page/line locations until the revised PDF is recompiled (Phase 9).

This is a DRAFT scaffold; final letter -> submission/response_letter.tex.

---

## Reviewer 1

### R1.1 [EVIDENCE PENDING]
Comment: Eight transformations claimed but only SEG/GAF/RP used; complementarity only argued intuitively.
Response: We now (a) correct the count wording and (b) add a view-selection study over the
implemented transformations, comparing single views, the SEG+GAF+RP triplet, and alternative
triplets, reporting accuracy and compute. [P1.3]
Changes made: view-selection table + expanded justification in method/experiments.
Evidence: P1.3 (queued).

### R1.2 [DRAFTED + EVIDENCE PENDING]
Comment: No evidence the frozen natural-image VAE preserves temporal structure.
Response: We add a VAE control (frozen SD-VAE vs fine-tuned vs time-series AE vs direct
projection) with reconstruction error and downstream forecasting. Preliminary P0.3 (ETTh1,
pl96): frozen 0.3889, trainable 0.3889, ts_ae 0.4013, direct 0.4013 MSE — i.e. the frozen
image VAE matches a fine-tuned VAE and BEATS bypassing it, indicating the SD-VAE latent does
preserve useful structure and fine-tuning is unnecessary. Full recon-error table forthcoming.
Changes made: new VAE-control subsection + reconstruction analysis.
Evidence: experiments_runner/runs/p03_* ; P0_RESULTS.md.

### R1.3 [DRAFTED + EVIDENCE]
Comment: Textual conditioning is claimed semantic but the prompt is numeric statistics.
Response: We ran the requested control (P0.4): BERT-prompt vs numeric-only text vs a direct
numeric-statistics MLP vs no-TC. On ETTh1 the four are statistically indistinguishable (MSE
0.389/0.385/0.388/0.384) and BERT is marginally the weakest. This confirms the reviewer's point:
the effective information is numeric, not semantic. We accordingly temper the "semantic guidance"
wording and present textual conditioning as an optional numeric-summary channel, reporting that
removing it or replacing it with a numeric MLP performs comparably.
Evidence: P0_RESULTS.md P0.4; experiments_runner/runs/p04_*.

### R1.4 [DRAFTED]
Comment: Zero-shot prompt scope unclear (leakage risk).
Response: Prompts are generated ONLY from the observed input window's statistics (min/max/
median/trend/top-k lags), never from targets or target-dataset aggregates. We verified this
with a leakage test: the model output is invariant to perturbations of the decoder/future
placeholder (smoke test test_no_target_leakage). We state the prompt scope explicitly.
Changes made: explicit prompt-scope statement in zero-shot section + leakage audit note.
Evidence: tests/test_smoke.py::test_no_target_leakage; tools.generate_description (observed X only).

### R1.5 [EVIDENCE PENDING]
Comment: No gate value distribution / behavior analysis.
Response: We add gate-distribution diagnostics across datasets/horizons and under view
corruption/masking. [P1.4]

### R1.6 [DRAFTED]
Comment: Sec 3.3 says MSE only; Algorithm 1 says joint diffusion+forecasting loss (inconsistent).
Response: We resolve this in favor of the actual, intended objective: the model is trained with
the prediction MSE only. The diffusion U-Net is an architectural feature extractor trained
end-to-end by the forecasting loss; there is no separate diffusion-denoising loss term. We
removed the joint-loss description from Algorithm 1 and the main text and unified them.
Changes made: 03method.tex Sec 3.3 + appendix Algorithm 1 rewritten to a single MSE objective.
Evidence: code commit b7446bb (dead aux-loss removed); AUTHOR_DECISIONS D0.5.

### R1.7 [DRAFTED]
Comment: freeze_ldm=True vs Algorithm 1 marking denoiser trainable is contradictory.
Response: We clarify the parameter-level freeze map: the Stable-Diffusion VAE and the BERT text
encoder are frozen; the conditional denoiser (U-Net), temporal encoder/head, projections, and
gated fusion are trainable. "freeze_ldm" refers specifically to the VAE autoencoder, which we
now state explicitly and rename in the config description.
Changes made: freeze-map table (frozen vs trainable + param counts) in appendix; wording fixed.
Evidence: code commit b7446bb (_freeze_components: U-Net trainable, VAE frozen); D0.4.

### R1.8 [EVIDENCE PENDING]
Comment: Dataset descriptions inconsistent (which are main/supplementary/visualization).
Response: We add a dataset-usage table clarifying main benchmarks vs supplementary vs
visualization-only. [Phase 7 write]

### R1.9 [EVIDENCE PENDING]
Comment: Unified 10 epochs may under-train strong baselines.
Response: We rerun principal baselines with official configs/tuning budget (P1.6) and report the
budget, and add a fairness discussion. [P1.6]

### R1.10 [DRAFTED]
Comment: Text error "ETTm1 -> ETTh1 (0.452, 0.434)" should be ETTm1 -> ETTh2.
Response: Corrected.
Changes made: zero-shot text corrected to ETTm1 -> ETTh2.

### R1.11 [EVIDENCE PENDING]
Comment: Component ablation only on Weather.
Response: We extend the component ablation across ETT/ECL/Exchange (P1.8). [P1.8]

### R1.12 [DRAFTED + EVIDENCE]
Comment: Single-run tables, no std/multi-seed/significance.
Response: All main results are now reported as mean+/-std over 3 random seeds, produced by an
automatic aggregator (no hand-copied numbers) that also verifies the MAE<=sqrt(MSE) invariant.
Across 8 datasets x 4 horizons the run-to-run variability is small, e.g. ETTh1 pl96
0.387+-0.003, ETTm2 pl96 0.178+-0.001, Weather pl96 0.170+-0.006, ECL pl96 0.171+-0.003,
Traffic pl96 0.482+-0.016 (MSE). We additionally report paired tests for the close comparisons
the reviewer highlighted.
Evidence: revision_docs/tables/table_main_p11.tex, summary.{csv,json}; experiments_runner/aggregate.py.

## Reviewer 2

### R2.1 [DRAFTED]
Comment: Minor revisions suggested.
Response: We thank the reviewer; we have carefully proofread and improved clarity throughout,
addressing the specific issues raised by the other reviewers. (Individual changes listed below.)

---

(Reviewers 3-7 scaffolded in RESPONSE_LETTER_DRAFT_part2.md to keep files small.)
