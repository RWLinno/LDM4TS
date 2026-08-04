# TECH_SCOUTING.md

Latest-technique scouting for the LDM4TS revision (as of 2026-08, primary sources).
Purpose: pick baselines/controls that directly answer reviewers and can be reproduced
fairly within the deadline. Each entry: venue/date, idea, official code, license/maintenance,
data+horizon support, reproduction cost, interface fit, reviewer IDs, adopt/reject reason.

Category tags: [BASELINE] add as comparison; [CONTROL] needed ablation; [METHOD] would change
proposed method (needs author confirmation before use).

---

## A. Time-series-as-image models (MOST DIRECT COMPARISON — LDM4TS is in this family)

### VisionTS (ICML 2025) [BASELINE]
- Idea: reformulate forecasting as image reconstruction via a frozen ImageNet-pretrained
  visual MAE; #1 zero-shot on GIFT-Eval (Nov 2024).
- Code: https://github.com/keytoyze/visionts (pip install visionts). Built ON thuml
  Time-Series-Library + MAE + GluonTS — same benchmark harness as our datasets.
- License: check repo (MIT-style typical). Actively maintained.
- Data/horizon: ETT/Weather/ECL/Traffic etc, standard horizons. Zero-shot + full-shot.
- Cost: LOW (inference-only zero-shot; pretrained). Interface fit: HIGH (same TSLib data).
- Reviewers: R5.2 (recent SOTA), R1.2/R5.1 (image-domain modeling), directly comparable
  to LDM4TS's visual framing.
- Decision: ADOPT as headline recent image-based baseline. The manuscript already cites
  VisionTS/TimeVLM for irregular setting; add it to the MAIN long-term table too.

### VisionTS++ (arXiv Aug 2025) [BASELINE]
- Idea: continual-pretrain visual MAE on large TS corpora; adds (1) vision-based filtering,
  (2) colorized multivariate->multi-subfigure RGB, (3) multi-quantile heads for probabilistic
  forecasting. SOTA, +6-44% MSE reduction, #1 in 9/12 probabilistic settings.
- Code: https://github.com/HALF111/VisionTSpp ; model on HF Lefei/VisionTSpp.
- Data/horizon: in- and out-of-distribution TSF; probabilistic. Cost: MEDIUM (pretrained
  base available; multivariate + quantile). Interface fit: HIGH.
- Reviewers: R5.2 (very recent SOTA), R3.2/R7.11 (probabilistic!), R1.1/R4 (multivariate
  RGB imaging vs our SEG/GAF/RP). Strong, directly-on-topic comparison for BOTH point and
  probabilistic tables.
- Decision: ADOPT (point + probabilistic). Highest-priority new baseline: it is the closest
  and most recent competitor to LDM4TS's core claim.

### ViTime (TMLR Oct 2025) [BASELINE]
- Idea: transform TS into binary images in a defined metric space; ViT backbone; point AND
  probabilistic; strong zero/few-shot robustness.
- Code: https://github.com/ikeyang/vitime (weights via Google Drive - Drive unreachable on
  our server; check HF mirror or ask author).
- Cost: MEDIUM. Interface fit: MEDIUM (own mapping/inverse-mapping pipeline).
- Reviewers: R5.2, R7.12 (robustness/zero-shot), R1.2 (image paradigm).
- Decision: ADOPT IF weights obtainable without Google Drive; else document as
  unreproducible-here and cite. Do NOT quote its paper numbers as aligned.

---

## B. Diffusion / probabilistic forecasting (answers R3.2/R7.11 probabilistic claims)

### NsDiff (ICML 2025 Spotlight) [BASELINE]
- Idea: Location-Scale Noise Model + uncertainty-aware noise schedule; models time-varying
  variance; SOTA CRPS/QICE, beats TMDM/CSDI/TimeGrad/TimeDiff/DiffusionTS.
- Code: https://github.com/wwy155/NsDiff (datasets auto-download; pretrain + run scripts).
- CRITICAL CAVEAT: README states "Table 6 MAE/MSE is reversed" in the published paper.
  The legacy LDM4TS repo ALREADY vendors NsDiff under src/LDM4TS/prob/ - we must re-run it
  ourselves with the correct metric orientation and NOT copy paper numbers. (ties to R7.10)
- Data/horizon: 9 datasets incl ETT/Traffic/Weather; CRPS+QICE. Cost: MEDIUM-HIGH (needs
  pretrain of mean/var estimator per dataset). Interface fit: HIGH (already vendored).
- Reviewers: R3.2, R3.3, R7.11 (proper probabilistic SOTA), R7.10 (fair rerun).
- Decision: ADOPT as the SOTA probabilistic baseline; RERUN under our split/horizon/samples.

### Legacy vendored probabilistic baselines (already in src/LDM4TS/prob/)
- CSDI, TimeGrad, SSSD, D3VAE, TimeDiff, TMDM, DiffusionTS, CSBI are already present.
- Decision: RERUN the subset used in Table 6 under identical protocol (R7.10). Do not trust
  the existing prob tables (predict_samples was broken; see PHASE3_REPORT).
- Metrics to add beyond CRPS/QICE: coverage-vs-width, reliability diagram, NLL/interval
  score, seed variability (R7.11).

### Diffusion-for-TS survey (arXiv Jul 2025)
- Use as the up-to-date reference map for related-work rewrite (R3.6) and to justify baseline
  selection. Cite primary papers, not the survey alone.

---

## C. Recent point-forecasting SOTA (answers R5.2 "baselines mostly 2023 or earlier")

### iTransformer (ICLR 2024 Spotlight) [BASELINE]
- Inverted attention over variate tokens. Code: https://github.com/thuml/iTransformer ;
  ALREADY in thuml Time-Series-Library (our data harness). Cost: LOW. Fit: HIGH.
- Decision: ADOPT (cheap, standard, same harness).

### TimeMixer (ICLR 2024) / TimeMixer++ (ICLR 2025) [BASELINE]
- MLP multiscale mixing; TimeMixer++ is a general pattern machine, SOTA long-term.
- Code: https://github.com/kwuking/TimeMixer (TimeMixer in TSLib). Cost: LOW-MED. Fit: HIGH.
- Decision: ADOPT TimeMixer (in TSLib); add TimeMixer++ if time permits.

### TimeXer (NeurIPS 2024) [BASELINE]
- Transformer with endogenous/exogenous reconciliation. Code: https://github.com/thuml/TimeXer.
- Cost: LOW-MED. Fit: HIGH (TSLib-style). Decision: ADOPT.

### TS foundation models (TimesFM-2.5, Chronos-2, Moirai-MoE, Time-MoE, MOMENT) [BASELINE, optional]
- Zero-shot generalists. Relevant to zero-shot table (R1.4/R3.9) and R5.2.
- Cost: MED-HIGH (large models; download; but inference-only zero-shot). Google Drive/some
  weights may be blocked - use HF where possible.
- Decision: ADOPT 1-2 (e.g., Chronos-2 or Moirai on HF) for the ZERO-SHOT comparison only,
  clearly labeled as foundation-model zero-shot (not same-budget trained). P1/P2 priority.

---

## D. VAE / autoencoder controls (answers R1.2/R5.1/R7.5 frozen-VAE justification)

These are CONTROLS for our own ablation, not external baselines. Reviewers demand evidence
that a frozen natural-image SD-VAE preserves TS structure.

- [CONTROL] Frozen SD-VAE (current default) — report SEG/GAF/RP reconstruction error.
- [CONTROL] Fine-tuned / trainable VAE — unfreeze SD-VAE (or train from scratch small VAE).
- [CONTROL] Time-series-specific autoencoder — a lightweight conv AE trained on the TS images.
- [CONTROL] Direct latent projection — skip VAE, project images to latent directly.
- Metric: reconstruction MSE/SSIM on SEG/GAF/RP + downstream forecast MSE/MAE.
- Reviewers: R1.2, R5.1, R7.5. Decision: ADOPT all four as the VAE ablation (P0.3).
- Cost: MEDIUM (4 variants x few datasets). Interface fit: HIGH (internal).

---

## E. Text-conditioning controls (answers R1.3/R4.8/R7.7)

- [CONTROL] BERT prompt (default), GPT-2-small, RoBERTa-base — encoder comparison already
  in appendix; RERUN to resolve the BERT-0.843 vs main-0.443 inconsistency (R7.7).
- [CONTROL] Numeric-statistics-only text (strip natural language) — isolates whether gains
  come from numbers vs semantics (R1.3).
- [CONTROL] Direct numeric-statistics MLP (no text encoder) — the key R7.7 control.
- [CONTROL] No-TC — ablation.
- Plus zero-shot prompt-leakage audit (R1.4): confirm prompts use ONLY the observed input
  window, not target-dataset aggregate stats/descriptions.
- Decision: ADOPT (P0.4). Cost: MEDIUM. Fit: HIGH (internal, output_type + prompt code).

---

## F. Fusion taxonomy (answers R3.1/R4.1/R4.3/R7.1 multi-source framing)

- No new external model needed; this is a framing + ablation task.
- [CONTROL] early/intermediate/late/hybrid fusion; add/concat/attention/gate operators
  (R4.3, R3.5). Position work in standard fusion taxonomy; reframe "multi-source" ->
  "single-origin multi-view / multi-representation hybrid fusion" (author-confirmed D0.3
  is X-only; framing change still needs a title decision).
- Reference: cite recent multimodal/multi-view TS fusion + Information Fusion taxonomy papers
  in related work (R3.6, R6.4). Decision: ADOPT as ablation (P2.2) + related-work rewrite.

---

## Summary: adopt list (priority order)

| Priority | Item | Type | Reviewers | Cost |
|----------|------|------|-----------|------|
| 1 | VisionTS++ (point+prob) | baseline | R5.2/R3.2/R7.11/R1.1 | MED |
| 2 | VisionTS | baseline | R5.2/R1.2 | LOW |
| 3 | NsDiff (RERUN, metric caveat) | baseline | R3.2/R7.11/R7.10 | MED-HIGH |
| 4 | iTransformer / TimeMixer / TimeXer | baseline | R5.2 | LOW |
| 5 | VAE controls (4-way) | control | R1.2/R5.1/R7.5 | MED |
| 6 | TC controls (encoder+numeric-MLP) | control | R1.3/R4.8/R7.7 | MED |
| 7 | Rerun vendored prob baselines under fair protocol | baseline | R7.10 | MED |
| 8 | ViTime (if weights reachable) | baseline | R5.2/R7.12 | MED |
| 9 | 1-2 TS foundation models zero-shot | baseline | R5.2 | MED-HIGH |
| 10 | Fusion taxonomy ablation | control | R4.3/R3.5 | MED |

## Reject / defer

- Google-Drive-only weights (ViTime unless mirrored; original dataset snapshot): server can't
  reach Google. Use HF mirrors; do NOT quote non-reproduced numbers as aligned (R7.10).
- Do NOT expand the proposed METHOD (no new [METHOD]-tag adoption) without author confirmation;
  scouting stays at baseline/control level to answer reviewers, not to enlarge scope.
- Chronos/Moirai/Time-MoE as SAME-BUDGET trained baselines: unfair (they are foundation
  models); only use as clearly-labeled zero-shot references.

