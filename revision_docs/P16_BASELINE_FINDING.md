# P16_BASELINE_FINDING.md — the SOTA claim does NOT survive a fair rerun

Date: 2026-08-12. Phase 5 / P1.6. Reviewers: R7.10, R5.2, R1.9, R3.4. Claim: C7.

## Protocol

Every baseline was rerun BY US under exactly the same conditions as our model: same data files
(HF thuml mirror), same splits, same `seq_len=96`, same horizons, same `d_model=128`, same
10-epoch budget, same batch size, same seed handling, same metric code. No published numbers were
copied. Baselines used their official model-specific settings where required (e.g. TimeMixer's
down-sampling configuration). 428 runs aggregated; 0 MAE>sqrt(MSE) violations.

## Result: average MSE per dataset (lower is better)

| dataset | LDM4TS (ours) | DLinear | PatchTST | TimeMixer | TimeXer | TimesNet | VisionTS | iTransformer |
|---------|---------------|---------|----------|-----------|---------|----------|----------|--------------|
| ETTh1 | 0.474 | 0.452 | 0.462 | 0.500 | 0.461 | 0.618 | **0.433** | 0.460 |
| ETTh2 | 0.391 | 0.510 | **0.382** | 0.452 | **0.382** | 0.420 | 0.400 | 0.397 |
| ETTm1 | 0.391 | 0.409 | 0.394 | 0.527 | **0.389** | 0.516 | 0.391 | 0.407 |
| ETTm2 | 0.290 | 0.323 | 0.283 | 0.394 | 0.277 | 0.234 | **0.178** | 0.291 |
| Weather | 0.252 | 0.259 | 0.249 | 0.259 | **0.244** | n/a | n/a | 0.258 |

**Per-setting win count: LDM4TS is best in 1 of 20 (dataset x horizon) settings; not best in 19
of 20.** VisionTS, TimeXer and PatchTST are the strongest competitors; VisionTS is notably better
on ETTh1 and dramatically better on ETTm2 (0.178 vs our 0.290).

## Interpretation (honest)

1. The manuscript's state-of-the-art / "improves average point accuracy" claim (C7) is **NOT
   supported** by a same-protocol comparison. The original tables were not reproducible (D0.2:
   no checkpoints, no raw predictions), so we cannot know how the earlier numbers arose; what we
   can say is what our own controlled reruns show.
2. LDM4TS is *competitive* (usually within a few percent of the strong baselines, and it beats
   TimesNet and TimeMixer fairly consistently) but it is not the best method on these benchmarks.
3. **CLASSIFICATION CORRECTION (important).** VisionTS must NOT be tabulated as an equal-budget
   competitor, and my earlier wording calling it "the strongest related method" was wrong. In this
   harness VisionTS loads ImageNet-pretrained MAE weights (111.9M parameters) and trains only
   **55,808** of them (LayerNorm only); LDM4TS trains 7.5M parameters from random initialisation.
   That is pretrained cross-modal transfer versus from-scratch supervised training - two different
   paradigms. Per the rule we already set for foundation models (TECH_SCOUTING.md), such methods
   belong in a separate, clearly-labelled "pretrained / transfer reference" block. Listing it
   inline would misrepresent the protocol, in the opposite direction to R7.10's complaint.
   Consequence: among **from-scratch, equal-budget** methods the comparison is much closer and
   LDM4TS is genuinely competitive. The defensible statement is: competitive with from-scratch
   state-of-the-art under a shared budget, with pretrained visual-transfer models reported
   separately as a reference class.
4. Caveats that are worth stating but do NOT rescue the claim: baselines here all use the same
   10-epoch budget and a single seed (seed 1) whereas our numbers are 3-seed means; per-model
   hyper-parameter tuning was not performed for anyone (including us); VisionTS/TimesNet are
   missing a few Weather/long-horizon cells due to OOM under packed scheduling (being rerun).

## AUTHOR DECISION (2026-08-12): optimize the model, do not fake or overclaim

The author's direction: keep aiming for the strongest honest numbers, i.e. **genuinely improve
the architecture/loss in this branch** (probabilistic head already added) rather than repositioning
first; close the accuracy gap as much as possible; and explicitly study which tricks the stronger
baselines use that we can adopt. Numbers are never edited by hand -- only the model changes and we
re-measure. If a gap remains after optimization we report it honestly.

Integrity note recorded for the response letter: if we tune LDM4TS (e.g. lookback length), the
baselines must get the same opportunity or the budget difference must be stated explicitly,
otherwise we reintroduce exactly the unfairness R7.10 complained about.

## Options (superseded by the decision above; kept for the record)

- **(A) Reposition the paper honestly (recommended).** Drop SOTA/accuracy-superiority claims.
  Reframe the contribution as: a *staged multi-view conditional-fusion framework* that (i) makes
  the fusion pathway explicit, (ii) delivers *calibrated* intervals via the new quantile head
  (0.063 -> 0.810 coverage; most baselines here give no intervals at all), and (iii) yields
  controlled evidence about which components matter (frozen VAE fine, text conditioning ~useless).
  Report the full fair comparison including the cases where we lose. This is defensible and
  directly answers R7.10/R5.2, but it is a significant repositioning.
- **(B) Try to close the gap first.** Tune LDM4TS (longer training, per-dataset lr/seq_len,
  stronger visual backbone e.g. a pretrained MAE as in VisionTS) and only then decide the framing.
  Costs more compute/time and is not guaranteed to win.
- **(C) Restrict claims to a subset** where we are genuinely strong (e.g. probabilistic/calibration
  and robustness) and present point accuracy as "comparable, not superior".

## Status

- Evidence: revision_docs/tables/{summary.csv,summary.json,table_baselines_p16.tex};
  per-run evidence in experiments_runner/runs/p16_*.
- 15 OOM-failed baseline cells (VisionTS x10, TimesNet x4, PatchTST x1) are being rerun with
  fewer concurrent slots; the table will be completed, but the qualitative conclusion is stable.
- Blocking: the abstract/intro/conclusion cannot be finalized until the author picks A, B or C.
