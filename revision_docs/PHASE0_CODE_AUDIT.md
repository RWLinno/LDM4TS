# PHASE0_CODE_AUDIT.md

Independent static verification of CRITICAL_CONTEXT findings vs working copy (IF branch).
Reconstructed 2026-08-04 (git-tracked). Read-only audit; repairs done in Phase 3.

- F1 output_type hardcoded 'without_TC' (model.py:254); --output_type inert. -> FIXED ea0a9e0.
- F2 TC generated only under without_FC (model.py:414); full got text=None. -> FIXED b7446bb.
- F3 diffusion aux loss dropped: hasattr(self,'auxiliary_loss') (model.py:468) always False;
  exp_long_term_forecasting.py backprops MSE only. -> FIXED b7446bb (D0.5 MSE-only).
- F4 predict_samples missing (exp_probabilistic_forecasting.py:249 -> AttributeError). -> FIXED cd2dd56.
- F5 ablation scripts: without_VE.sh used without_TE; 21 scripts used undefined --gate_dim. -> FIXED 4d39928.
- F6 VE.py has 7 transforms (SEG/GAF/RP/STFT/wavelet/mel/MTF), paper says 8. -> wording fix (R1.1/R4.7).
- F7 VAE=CompVis/stable-diffusion-v1-4; BERT loaded twice (model.py:46 used, :291 dead). -> FIXED 8747a19.

Missing inputs confirmed: no datasets/checkpoints/raw predictions in handoff (D0.2).
