# REVIEW_MAPPING.md

reviewer-item -> code -> experiment(PID) -> table/figure -> LaTeX. Reconstructed 2026-08-04.
LaTeX under paper_working/original_baseline/ (contents/, appendix/, table/).

## R1
- R1.1 VE.py / P1.3 / Table5+view-combo / 03method.tex:22, appendix/F
- R1.2 VAE frozen / P0.3 / recon table / appendix/D_Algorithm
- R1.3 TC path / P0.4 / Table9 / Discussion4TextualFeature
- R1.4 prompt gen / P0.4 leakage / Table4 / exp_zero_shot
- R1.5 uagf_gate / P1.4 / gate-dist fig / 03method:106-116
- R1.6 loss / P0.2 / - / 03method:118 vs E_Pseudo:108 [implemented]
- R1.7 freeze / (freeze map) / TableA.11 / model_parameters.tex [implemented]
- R1.8 - / - / - / dataset desc
- R1.9 10 epochs / P1.6 / - / A_Experimental_Details
- R1.10 text err / - / Table4 / zero-shot text
- R1.11 ablation / P1.8 / Table5 / ablation_components
- R1.12 single-run / P1.1 / all tables / all table/*

## R3
- R3.1 framing / P2.2 / - / title,intro,method
- R3.2 model_prob / P1.5 / Table6 / appendix prob
- R3.3 sampling / P1.5 / reliability fig / D_Algorithm
- R3.4 config / P1.6 / - / A_Experimental_Details
- R3.5 ablation / P2.2,P1.3 / Table5 / experiments
- R3.6 - / TECH_SCOUTING / - / relatedwork
- R3.7 claims / P0/P1 evidence / - / abstract,intro,concl
- R3.8 loss / P0.2 / - / 03method:118 [implemented]
- R3.9 count / - / Table C.18 / zero-shot,appendix C

## R4
- R4.1 framing / - / - / title
- R4.2 VE / P1.3 / view table / experiments:127
- R4.3 taxonomy / P2.2 / - / intro,method,relatedwork
- R4.4 CRPS/QICE / P1.5 / Table6 / experiments prob
- R4.5 input_len / P1.9 / Fig5a / experiments
- R4.6 gate corruption / P1.4 / robustness fig / experiments
- R4.7 8 transforms / P1.3 / Table5 / 03method:22,appendix/F
- R4.8 encoder / P0.4 / Table9 / Discussion4TextualFeature [implemented]

## R5
- R5.1 VAE / P0.3 / recon table / D_Algorithm
- R5.2 baselines / P1.6+P2.3 / Tables2-4,6 / experiments
- R5.3 single-run / P1.1 / all tables / table/*
- R5.4 Figure2 / Phase6 / Figure2 / figure/,03method

## R6 (WRITE)
- R6.1 abstract / - / - / 00abstract
- R6.2 abbrev / - / - / front matter
- R6.3 keywords / - / - / main.tex
- R6.4 litreview / TECH_SCOUTING / - / relatedwork
- R6.5 novelty / - / - / intro
- R6.6 citations / - / - / relatedwork
- R6.7 diff / TECH_SCOUTING / - / relatedwork
- R6.8 figures / - / Fig4-9 / experiments captions
- R6.9 analysis / P1 evidence / tables / experiments
- R6.10 limitations / - / - / new section
- R6.11 conclusion / - / - / 05conclusion
- R6.12 impact / - / - / 05conclusion

## R7
- R7.1 framing / - / - / title
- R7.2 mask / P0.1 / Figure2 / 03method:41 vs E_Pseudo:31 [implemented]
- R7.3 math / (unify) / - / 03method,appendix F/H
- R7.4 theory / - / - / appendix I (prove/remove)
- R7.5 VAE scaling / P0.3 / recon table / D_Algorithm:10
- R7.6 grayscale/freeze / (freeze map) / TableA.11 / model_parameters [implemented]
- R7.7 encoder / P0.4 numeric-MLP / Table9 / Discussion4TextualFeature [implemented]
- R7.8 few-shot invariant / P1.2 / Tables2-4 / few_shot tables
- R7.9 uncertainty / P1.1 / all tables / table/*
- R7.10 baseline fairness / P1.6 / Table6,A.14 / table/*,baselines
- R7.11 probabilistic / P1.5 / Table6+reliability / appendix prob
- R7.12 robustness / P2.1 / robustness tables / experiments
- R7.13 efficiency / P1.7 / efficiency table / table/efficiency
- R7.14 ablation / P1.8,P1.4 / Table5 / ablation,experiments

Notes: EXP items depend on repaired code (done) + author decisions (done) + budget approval.
Figure 2 (R5.4,R7.2) is Phase 6 after verified tensor flow + D0.3 (X-only, confirmed).
