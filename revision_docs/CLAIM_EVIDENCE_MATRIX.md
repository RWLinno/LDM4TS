# CLAIM_EVIDENCE_MATRIX.md

Reconstructed 2026-08-04 (git-tracked). Status: UNVERIFIED/TRACED/REPRODUCED/REFUTED/RETRACTED.

| ID | Claim | Location | Status | Note |
|----|-------|----------|--------|------|
| C1 | Multi-source conditional fusion | title/abstract/intro | CONTESTED | R3.1/R4.1/R7.1; reframe multi-view (title decision pending). |
| C2 | 8 visual transformations | intro/appendix | REFUTED(partial) | VE.py has 7; paper counts GASF+GADF as 2. R1.1/R4.7. |
| C3 | TC provides semantic guidance | method/F.4 | CONTESTED | prompt=numeric stats; needs numeric-MLP control. R1.3/R7.7. |
| C4 | Joint diffusion+prediction objective | Alg1 | REFUTED->RESOLVED | code dropped aux loss; D0.5=MSE-only, paper to match. R1.6/R3.8. |
| C5 | freeze_ldm freezes LDM | Table A.11 | CONTESTED->RESOLVED | freezes VAE; denoiser now fully trainable (D0.4). R1.7/R7.6. |
| C6 | BERT default text encoder | appendix K | TRACED | 2x BERT (1 dead, removed). Table9 BERT 0.843 vs main 0.443. R4.8/R7.7. |
| C7 | Long-term SOTA | Table 2 | UNVERIFIED | no artifacts; reproduce+seeds. R1.12/R5.3/R7.9. |
| C8 | Few-shot results | Table 3 | UNVERIFIED/IMPOSSIBLE | R7.8 MAE>sqrt(MSE); regenerate. |
| C9 | Zero-shot transfer | Table 4/C.18 | UNVERIFIED | 6 vs 8 count; leakage audit. R1.4/R3.9. |
| C10 | Calibrated probabilistic | Table 6 | UNVERIFIED/OVERSTATED | predict_samples was broken(fixed); need coverage/reliability/NLL. R3.2/R7.11. |
| C11 | Efficiency 6.7M params | efficiency table | MISLEADING | excludes frozen BERT+VAE (total 198.3M confirmed). R7.13. |
| C12 | Robustness to irregular/noisy | intro/robustness | OVERSTATED | Exchange is regular; no controlled corruption. R7.12/R4.6. |
| C13 | d(X1,X2) ~ d(V(X1),V(X2)) | appendix I | UNSUPPORTED | prove-or-remove. R7.4. |
| C14 | I(X;Z)>=I(X;Zv)+I(X;Zt) | appendix I | UNSUPPORTED | prove-or-remove. R7.4. |

All rows need author confirmation and/or reproduction before written as fact.
