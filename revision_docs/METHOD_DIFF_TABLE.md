# METHOD_DIFF_TABLE.md — Intended vs Submitted vs Repaired

Phase 2 deliverable. Reconstructed 2026-08-04 (git-tracked). All author decisions confirmed
(see AUTHOR_DECISIONS.md). REPAIRED column reflects what was IMPLEMENTED in Phase 3.

| Row | INTENDED (paper) | SUBMITTED (code, file:line) | REPAIRED (Phase 3, committed) | Decision |
|-----|------------------|-----------------------------|-------------------------------|----------|
| 1 Data flow | 03method.tex:41 says "complete masked future region", but Alg 1 (E_Pseudo.tex:31-84) builds I_phi from observed X_norm only; z_0 = s*E(I_phi). | model.py:399-409 images from x_enc only; x_dec/mask ignored. No masked future. | D0.3=X-only: keep code; fix the one main-text sentence. Verified no target leakage (smoke test). | D0.3 CONFIRMED (A) |
| 2 Objective | Sec 3.3 says MSE only; Alg 1 says joint L=lambda_diff*L_diff+lambda_pred*L_pred (no numeric weights). | Prediction MSE only; aux diffusion loss computed (model.py:224) but dropped by dead hasattr guard (model.py:468). | D0.5=MSE only: removed aux loss + auxiliary_weight + dead guard (commit b7446bb). | D0.5 CONFIRMED (A) |
| 3 output_type routing | ablation switch, default full. | model.py:254 hardcoded 'without_TC'; --output_type inert; ablation branches dead. | read from config, default full (commit ea0a9e0). Smoke test: all 10 variants honored. | fixed [n] |
| 4 Full components | full = VE+VAE(frozen)+MMCG-UNet with FC+TC cross-attn + temporal + gate. | TC only under without_FC (model.py:414); TC/FC mutually exclusive; submitted full = FC-only. | D0.4=TC+FC coexist: rewrote branch so full passes both (commit b7446bb). Smoke test confirms. | D0.4 CONFIRMED (A) |
| 5 Freeze | freeze_ldm=True freezes VAE; Alg 1: denoiser+temporal+gate trainable. | _freeze_components froze VAE+2xBERT + U-Net non-attn params (denoiser partially frozen); VAE decode under no_grad. | D0.4: U-Net fully trainable; VAE frozen but decode grad flows to U-Net (commit b7446bb). | D0.4 CONFIRMED (A) |
| 6 Sampling | iterative reverse diffusion; DDIM default 20 steps; prob=100 samples. | model.py:207-234 ONE random timestep even at eval, single step. Not reverse sampling. | iterative reverse diffusion at inference + stochastic flag (commit a547603). | fixed [n] |
| 7 Probabilistic | S=100 sampled trajectories -> CRPS/QICE. | exp_probabilistic_forecasting.py:249 calls predict_samples which did not exist -> AttributeError. | implemented predict_samples returning [B,pred_len,D,S]+mean (commit cd2dd56). Smoke test passes. | fixed [n]; claim scope R3.2 open |
| 8 #Transforms | claims 8 (GASF+GADF split); uses SEG+GAF+RP. | VE.py has 7 (GAF not split). | reconcile in paper (correct count); code unchanged for now. | wording, R1.1/R4.7 |
| 9 Text encoder | BERT-base-uncased default (D_Algorithm.tex:174); appendix: GPT-2(0.627)/RoBERTa(0.656) beat BERT(0.843). | 2x BERT loaded (model.py:46 used, :291 dead). | D0.6=keep BERT; removed dead 2nd BERT (commit 8747a19). | D0.6 CONFIRMED (A) |
| 10 Ablation scripts | LDM/VE/TE/TC/FC. | without_VE.sh used without_TE; 21 scripts used undefined --gate_dim. | fixed --gate_dim->--d_fusion, without_TE->without_VE (commit 4d39928). | fixed [n] |

## Commit map (IF branch)

ea0a9e0 output_type | b7446bb TC+FC+loss+freeze | a547603 sampling | cd2dd56 predict_samples |
8747a19 dup BERT | 4d39928 scripts | c0243d1 smoke tests | 83c42cd prompt_bank.

All pure-bug fixes applied and verified by 8/8 smoke tests + a tiny end-to-end ETTh1 run
(mse 0.7999, mae 0.4430, MAE<=sqrt(MSE) holds). See PHASE3_REPORT.md.
