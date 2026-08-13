# ACCEPTANCE_REVIEW.md — will this revision be accepted?

Date: 2026-08-13. Manuscript INFFUS-D-26-03131 (Information Fusion), major revision.
Assessed against: the final `paper_working/revised` manuscript (44pp), `revision_docs/response_letter.tex`
(18pp, 60 items), the experimental record (500 aggregated runs) and `EXPERIMENT_AUDIT.md`.

**This document is for the author only.** It is deliberately adversarial: I have tried to read each
item as the reviewer who wrote it would, assuming they will re-read their own comment, look for the
specific thing they asked for, and notice when they got something adjacent instead. Where our answer
is good I say so, but the value here is in the failures.

---

## 1. Headline assessment

*Updated 2026-08-13, submission gate. Since the previous revision of this document: the reconstruction-error table was added; the diverged baseline cell was excluded and footnoted; the zero-shot block was explicitly scoped to the original submission; the experimental matrix reached 138/140 baseline cells and full replication of the probabilistic study; the R4.5 lookback and R1.5/R4.6 Weather results are now quoted from finished runs; the abstract, introduction and conclusion were rewritten to lead with the gate result and the trained intervals; and an automated gate (`verify_claims.py`, 29 checks) now enforces prose-table agreement. That gate caught one real overgeneralisation, corrected below.*

**Probability of acceptance without a further revision round: low (~10%),** up from <5%. Seven
reviewers and 60 items make a clean first-pass accept unlikely regardless of quality, but the
revision no longer contains a self-contradiction and only one substantive request is now refused
outright.

**Most likely outcome: a second (minor-to-moderate) revision (~50%), rejection ~30%, and eventual
acceptance after one or two further rounds at ~45–50% overall** — up from 30–35%. What moved the
estimate:

- **Three PARTIALs became YES for the price of one CPU-hour.** R1.2, R5.1 and R7.5 all asked whether
  the frozen natural-image latent space preserves these views. We were answering with downstream
  forecasting MSE, which is a different quantity. The reconstruction table answers the actual
  question and answers it favourably (EV 0.72–0.95, SSIM 0.81–0.95, beating a same-compression
  reference on SSIM in all six view×dataset combinations). This was the highest-leverage item on the
  previous list and it is now closed.
- **The zero-shot self-contradiction is gone.** Previously our text claimed everything had been
  regenerated while one block had not. A reviewer needed only to read our own appendix to catch it.
  It is now declared in the table caption, the surrounding prose, and letter items R1.4 and R3.9. The
  gap remains, but a disclosed gap is a different class of problem from a contradiction.
- **Data hygiene is now symmetric.** The diverged TimesNet cell is excluded and footnoted under the
  same rule as our own degraded Traffic runs. This removes the most damaging possible attack on
  R7.10 — our strongest answer — at the cost of one nominal win.
- **The matrix is complete.** The previously orphaned cells were run, so the baseline table no longer
  has holes that invite questions, and the probabilistic cells reach full replication.

**What has not moved: the seed request.** R1.12, R5.3 and R7.9 asked for seed variability; the code is
fixed but the re-run is deferred. This remains the single largest rejection risk and it is unchanged
by this iteration.

**One correction found by the automated gate.** The letter's R4.6 answer had claimed the temporal-only
fallback stays "within $0.5\%$ of the full model", which is true on ETTh1 ($+0.4\%$, $+0.5\%$) but not
on Weather, where the short-horizon fallback costs $+7.8\%$. Both documents now give all four values
and describe the fallback as bounded rather than free. This was an overgeneralisation from one dataset,
the same error class the audit flagged for the view study, and it is the kind of thing a careful
reviewer checks — worth noting that it survived several manual passes and was caught only by the
mechanical check.

## 2. Item-by-item verdict

Legend: **YES** = the reviewer is likely satisfied. **PARTIAL** = they got something related but not
what they asked for, and may push back. **NO** = the request is not met.

Tally: **YES 38, PARTIAL 17, NO 5.** (Previous iteration: YES 33, PARTIAL 22, NO 5.)

### Reviewer 1 (12 items) — YES 7, PARTIAL 4, NO 1

| Item | Verdict | Why, read as R1 would read it |
|------|---------|-------------------------------|
| R1.1 eight transforms claimed, three used; complementarity intuitive | **PARTIAL** | The count is fixed and a leave-one-view-out study now exists, which is more than we had. But R1 asked why *these three*, and a leave-one-out on the chosen triplet does not answer that — it never compares SEG/GAF/RP against STFT, wavelet, Mel or MTF. We say we did not evaluate them. That is honest and it is also exactly the gap R1 identified. Expect: "the choice of views is still not justified." |
| R1.2 no evidence the frozen image VAE preserves temporal structure | **YES** (was PARTIAL) | Now answered with the quantity actually asked for. Reconstruction of each view through the frozen autoencoder on 256 held-out windows: EV 0.72–0.95 and SSIM 0.81–0.95 on SEG/RP, beating a same-compression resampling reference on SSIM in all 6 view×dataset combinations, with SEG/ETTh1 the decisive case (resampling EV −0.443 vs +0.722). The added small-AE contrast — better reconstruction, worse forecasting — pre-empts the obvious counter-question. Residual weakness: the downstream control is still one run per cell. |
| R1.3 textual conditioning described as semantic but is numeric | **YES** | Four-way control, we concede the point fully, and we go further than asked by reporting that removing the channel entirely is statistically indistinguishable. Hard to argue with a response that concedes. |
| R1.4 zero-shot prompt construction / leakage | **PARTIAL** | The code-level answer is sound (observed-window statistics only, plus an invariance test on the future placeholder), and this is a property of the implementation, which is unchanged. The zero-shot table remains the original submission's, but that is now stated in the caption, the prose and this item rather than left for R1 to discover — so it is a disclosed limitation instead of a contradiction. R1 may still want the block regenerated. |
| R1.5 gate values / distribution never shown | **PARTIAL** | We substituted a different and arguably better experiment (operator comparison + branch isolation), and it is our best result. But R1 asked for the **distribution of gate values across datasets and horizons**, and we do not provide it. Substituting an experiment is a legitimate move only if the reviewer agrees it answers the underlying question; some will, some will say "I asked to see the gate values." |
| R1.6 Section 3.3 MSE vs Algorithm 1 joint loss | **YES** | Contradiction removed, one objective stated once, and we explain that the denoiser is trained through the forecasting loss. |
| R1.7 freeze_ldm=True vs trainable denoiser | **YES** | Parameter-level freeze map with counts. Clean. |
| R1.8 inconsistent dataset descriptions | **YES** | Corrected, with roles and provenance stated. Minor item, fully closed. |
| R1.9 uniform 10-epoch budget may under-train strong baselines | **PARTIAL** | We equalise the budget and disclose it, but R1's concern is that 10 epochs is *insufficient*, and equalising an inadequate budget does not answer that. The specific exposure is now closed: the one baseline that diverged under this budget (`p16_ETTh1_TimesNet_pl720`) is excluded and footnoted rather than reported as TimesNet's capability, so the table no longer flatters us on that cell. The general concern stands. |
| R1.10 "ETTm1 → ETTh1" should be ETTh2 | **YES** | Fixed; the table values were already right. |
| R1.11 ablation only on Weather | **PARTIAL** | Now two datasets, which is the right direction. But the fusion and lookback studies are one run per cell and the view study two, so "multi-dataset *and* replicated" is only half met. |
| R1.12 single runs, no variability or significance | **NO** | This is the item that most endangers the paper. R1 asked for standard deviations over seeds. We provide three repeated runs of one identical configuration, and we tell them plainly that `--seed` had no effect and the dispersion is non-determinism. We fixed the code but did not re-run. Any reviewer reading the appendix gets the message that their request was understood and declined. Honest, but not satisfied. |

### Reviewer 2 (1 item) — YES 1

| Item | Verdict | Why |
|------|---------|-----|
| R2.1 minor revision | **YES** | We thank them and volunteer that the revision turned out larger than minor. No risk. |

### Reviewer 3 (9 items) — YES 6, PARTIAL 3

| Item | Verdict | Why |
|------|---------|-----|
| R3.1 "multi-source" is really multi-representation | **YES** | Title and framing changed to single-origin multi-view, and related work now explicitly separates our setting from the multi-sensor literature it cites. This is precisely what was asked. |
| R3.2 probabilistic evidence does not support "calibrated" | **YES** (with a caveat) | We independently found the failure they suspected (mean PICP@90 0.0619 against 0.90), diagnosed the mechanism, added an explicit quantile objective, and report the fix. Caveat: post-fix coverage is mean 0.8137 with a worst cell at 0.698, so a strict reader can say the intervals are *still* miscalibrated. We say so ourselves, which is the best available position. |
| R3.3 sampled distribution not shown to match the true conditional | **PARTIAL** | We report coverage/width/reliability/NLL and explicitly limit claims to empirical diagnostics. We do not demonstrate distributional correctness, because we cannot. R3 may accept the scoping or may regard the question as unanswered. |
| R3.4 fairness of the 10-epoch protocol | **PARTIAL** | Same exposure as R1.9. |
| R3.5 ablation should validate the fusion mechanism, not just remove modules | **YES** | This is the item we answer best. Varying the *operator* while holding information constant is exactly the requested design, and the effect is large ($2$–$6\%$) and replicates across datasets. |
| R3.6 literature review is partial and uncritical | **YES** | Rewritten with a gap statement, de-clustered citations, and an explicit contrast with the closest family. Judgement call, but likely accepted. |
| R3.7 claims stronger than the evidence | **YES** | We removed or qualified every flagged claim and added a statement of what we did not run. This is the item where our transparency pays off most directly. |
| R3.8 complete objective in the main text | **YES** | Done, and consistent with the pseudo-code. |
| R3.9 six versus eight zero-shot scenarios | **YES** (was PARTIAL) | The count is reconciled, the reason for the discrepancy stated, and the provenance of the block now declared explicitly in the caption and the text. The self-contradiction that made this item dangerous — claiming everything was regenerated while this table was not — is gone. |

### Reviewer 4 (8 items) — YES 4, PARTIAL 3, NO 1

| Item | Verdict | Why |
|------|---------|-----|
| R4.1 "multi-source" misleading | **YES** | Same as R3.1. |
| R4.2 other view combinations untested | **PARTIAL** | We test the three two-view subsets obtained by dropping one view. We do not test single views, nor any triplet drawn from the four unevaluated transformations. R4 asked about "other combinations" and got one family of them. |
| R4.3 position the work in the fusion taxonomy | **YES** | Explicit classification (feature-level view fusion inside a generative latent model, plus decision-level gated fusion) with a contrast against sensor-fusion practice. Directly responsive, and it suits the venue. |
| R4.4 CRPS and QICE tell inconsistent stories | **YES** | We confirm the inconsistency, explain *why* (CRPS rewards sharpness and is dominated by point error; QICE is insensitive to a globally collapsed scale), and act on it. This converts a criticism into a finding. |
| R4.5 Fig 5a says 512 optimal but experiments use 96 | **YES** | Now answered with data, and the answer is more useful than the original claim: the optimum is dataset-dependent (monotonic gains to $L=512$ on Weather, $L=96$ best on ETTh1). It also gives $L=96$ two independent justifications. The cost is that we are declaring a figure in our own submitted paper unreliable. |
| R4.6 robustness claims lack view-corruption experiments | **NO** | No corruption suite exists. We narrow the claim and offer adjacent evidence (zeroing a view is the strongest corruption; the temporal-only row bounds the fallback). That is a reasonable argument but it is not the experiment requested, and R4 asked for it specifically. |
| R4.7 justify excluding STFT, wavelet, Mel, MTF | **PARTIAL** | We justify by scope ("not evaluated, no claim made") plus a cost argument. That is honest, but it is a declaration rather than a justification. R4 wanted to know whether the excluded transforms would help. |
| R4.8 GPT-2 and RoBERTa score better yet BERT is default | **YES** | Settled by the stronger control: a numeric MLP with no language model at all matches BERT, so encoder choice is not the operative variable. Better than the comparison they asked for. |

### Reviewer 5 (4 items) — YES 2, PARTIAL 2

| Item | Verdict | Why |
|------|---------|-----|
| R5.1 justify the frozen VAE, compare with fine-tuning | **YES** (was PARTIAL) | Both halves now answered: the fine-tuning comparison was already clean (frozen ≈ fine-tuned), and the justification half is now empirical via the reconstruction table rather than inferred from downstream accuracy. Still one run per cell on the downstream side. |
| R5.2 baselines are dated; add recent SOTA and more irregular datasets | **PARTIAL** | The baseline half is well answered — VisionTS, TimeXer, iTransformer, TimeMixer all retrained by us. The dataset half is not: **no additional irregular datasets were added**, and we now (correctly) concede that Exchange is not irregular either. So on R5's own terms the irregular-data evidence went *down*, not up. |
| R5.3 report 3–5 seeds with mean and std | **PARTIAL** | We report three repeated runs with dispersion, honestly relabelled. Whether this counts depends on whether R5 cares about the word "seed" or about having a dispersion at all. R5's phrasing ("3–5 seeds") suggests the former. |
| R5.4 Figure 2 unclear | **YES**, conditional on the author | The letter describes a redraw that addresses each named confusion. I cannot verify the final figure, and the item's fate rests entirely on the author's rendering. |

### Reviewer 6 (12 items, mostly writing) — YES 11, PARTIAL 1

| Item | Verdict | Why |
|------|---------|-----|
| R6.1 abstract needs substantial revision | **YES** | Rewritten to separate what is verified from what is not, including the coverage numbers and the competitive-not-superior position. |
| R6.2 add abbreviations | **YES** | New abbreviation table in the front matter. |
| R6.3 avoid keywords repeating the title | **YES** | Keywords rewritten for specificity. |
| R6.4 literature review too weak; state the gap | **YES** | Gap statement added; three lines of work bounded. |
| R6.5 state the novelty point by point | **YES** | Three numbered contributions, each tied to an experiment. Some risk: see §3.2 on whether the claim set is *enough*, which is a different question from whether it is clearly stated. |
| R6.6 avoid citation clustering | **YES** | Clusters broken up with per-method annotation. |
| R6.7 differentiate from existing research | **YES** | Explicit contrast with the time-series-as-image family, including where that family beats us. |
| R6.8 are the supplementary figures necessary | **PARTIAL** | Captions rewritten to state each figure's question; the final selection is the author's and is not yet settled. |
| R6.9 data and results analysis too weak | **YES** | This is where the revision improved most: an interpretive analysis, attribution between branches, a synthesis paragraph, and dispersion used to decide which differences are resolvable. Should satisfy. |
| R6.10 add limitations | **YES** | Explicit paragraph naming the observed-window design, the feature-extractor role of the diffusion module, residual under-coverage, the frozen-VAE mismatch, and the cost of the text channel. |
| R6.11 conclusion should state key outcomes | **YES** | Five numbered outcomes, each traceable to a table. |
| R6.12 add long-term impact | **YES** | Closes on the staging principle plus two transferable cautions. |

### Reviewer 7 (14 items) — YES 9, PARTIAL 3, NO 2

| Item | Verdict | Why |
|------|---------|-----|
| R7.1 "multi-source" not justified | **YES** | As R3.1. |
| R7.2 forecasting mechanism unclear (masked future vs Alg 1) | **YES** | The incorrect wording is gone, dimensions given, leakage tested. Directly responsive. |
| R7.3 inconsistent mathematical definitions | **YES** | RP/GAF definitions and the forward-process notation unified and matched to the implementation. |
| R7.4 Appendix I theoretical claims unsupported | **YES** | Withdrawn, with a stated reason for each (the transforms are not isometries and discard the window's level; the information inequality fails when representations share information). Choosing removal over informal restatement is what R7 asked for. |
| R7.5 frozen VAE and latent scaling not justified | **YES** (was PARTIAL) | The preservation argument is now measured (see R1.2), and the reconstruction measurement applies the scaling constant and its inverse on the encode/decode paths, so it doubles as a check that the scaling is applied consistently. The constant itself is the pretrained model's standard value, not a tuned hyper-parameter. |
| R7.6 grayscale / freeze_ldm inconsistencies | **YES** | Config table corrected on all three rows (channels, freeze semantics, `d_model`). |
| R7.7 text encoder identity, missing numeric control | **YES** | Numeric-MLP control added; the duplicate unused BERT instance removed. |
| R7.8 impossible few-shot metric values | **YES** | The cleanest win in the set: all 144 few-shot runs regenerated, invariant asserted per run, 0 violations, and the check lives inside the table-generating script. |
| R7.9 no uncertainty quantification over runs (critical) | **NO** | Same as R1.12, and this reviewer flagged it as critical. We give dispersions over repeated runs and explicitly decline to claim significance. A reviewer who marked this critical is unlikely to accept a declined request. |
| R7.10 baseline comparisons not fair (critical) | **YES** | We did exactly what was demanded — discarded every published number, retrained seven baselines under one protocol — and then reported that the result contradicts our own claim. Also handled the inverse error correctly by keeping pretrained transfer models in a separate class. This should fully satisfy. |
| R7.11 probabilistic claims only partially supported | **YES** | Coverage/width/reliability/NLL now reported, negative result stated, remedy provided and its residual gap disclosed. |
| R7.12 robustness overstated; Exchange is not irregular | **PARTIAL** | The wording half is fully fixed (Exchange relabelled, the irregular-sampling claim deleted everywhere). The evidence half is not: no corruption experiments. R7 raised both. |
| R7.13 efficiency excludes frozen components | **YES** | 7.5M trainable against 200.63M total, plus memory, latency and the cost of 100-sample probabilistic inference. The legacy table's 6.7M is now asterisked as trainable-only. |
| R7.14 ablations limited to one dataset; inconsistent dataset counts | **PARTIAL** | Two datasets now, counts corrected, but replication depth is one to two runs per cell and there is no sampling-step ablation. |

---

## 3. The biggest rejection risks, ranked

### 3.1 The seed request, declined three times over (R1.12, R5.3, R7.9 — R7.9 is critical)

Three independent reviewers asked for seed-based variability. Our appendix now tells them, in
writing, that `--seed` had no effect when the runs were produced, that the reported dispersion is
GPU non-determinism, and that the re-run is deferred. **This is the item most likely to sink the
paper**, for two reasons. First, it is a declined request from three reviewers, one of whom marked it
critical. Second, our own disclosure hands them the argument: a reviewer does not have to discover
anything, they only have to read our appendix and conclude that the requested experiment was not
performed. There is no rhetorical fix. The only real answer is to run it.

### 3.2 "What is the contribution?" now that the accuracy claim is gone

The revision withdraws state-of-the-art and superiority claims (best in 1 of 20 settings, +3.3% mean
gap to the best equal-budget baseline). What remains is: a staged fusion design with good
mechanism-level evidence, a calibration negative result plus a working fix, and controlled component
findings including two negative ones. For a highly selective fusion venue, a reviewer can reasonably
ask whether that constitutes a contribution or a well-documented null result. R3.7 and R6.5 are the
natural hooks. Our best defence is the gate evidence, which is genuinely strong and directly on the
venue's topic — the manuscript now leads with it, and that positioning matters.

### 3.3 Two configurations coexisting in one paper (audit A2)

We disclose in `appx:provenance` that the ablation and lookback studies use a corrected segmentation
period while the main, few-shot, probabilistic and baseline tables do not, and that the ablation
reference row is therefore not the main-table model (0.3824 vs 0.3873). This is the honest treatment
and it is the conservative direction (the correction would improve our numbers). But a sharp reviewer
may still object that a paper should characterise one model, and that ablations which do not describe
the tabulated system are of limited value. Nobody asked for this, so it is an *unforced* new
vulnerability introduced by our own disclosure — which I still judge to be the right call, but it
should be anticipated.

### 3.4 The zero-shot block still has no regenerated evidence (R1.4) — DOWNGRADED

**Was the largest internal inconsistency; now a disclosed gap.** The table caption, the prose and
letter items R1.4/R3.9 state that this is the one block carrying the original submission's values,
with no multi-run dispersion and no per-run evidence record, and that it should be read as indicative.
A reviewer can still object that one table lacks the guarantees the others carry — but they can no
longer catch us claiming otherwise, which is what made this dangerous. Regenerating it needs a source
model per transfer pair (8 pairs, ~5 h each).

### 3.5 Robustness has no experiments (R4.6, R7.12)

Two reviewers asked; we narrowed the claim instead. The adjacent-evidence argument (view-zeroing as
maximal corruption; the temporal-only row as a fallback bound) is decent and I would deploy it, but a
reviewer who wants a corruption sweep will note that they asked for one and did not get one.

### 3.6 Reconstruction error — RESOLVED

Measured directly and reported beside the existing control. The frozen autoencoder preserves all
three views (EV 0.72–0.95, SSIM 0.81–0.95 on SEG/RP) and beats a same-compression reference on SSIM in
all six view×dataset combinations. The one pointwise exception (GAF) is stated and explained rather
than buried, and the small-AE contrast — better reconstruction, worse forecasting — pre-empts the
counter-question a sharp reviewer would ask. Residual: the *downstream* VAE control is still one
training run per cell, so a reviewer wanting replication there is not fully satisfied.

### 3.7 The diverging baseline cell — RESOLVED

`p16_ETTh1_TimesNet_pl720` is excluded from every quoted aggregate, printed as `‡`, and explained in
both the caption and the prose, under the same rule that excludes three of our own degraded Traffic
runs. The prose states the symmetry explicitly. Cost: one nominal win (TimesNet 15/15 rather than
16/16 shared settings). This removes the most damaging available attack on R7.10 and converts a
liability into a demonstration of even-handed data hygiene.

---

## 4. What to do next, ranked by cost/benefit

### 4.1 VAE reconstruction error table — DONE

Delivered on CPU in ~150 s of compute: 256 held-out windows × 2 datasets × 3 views × 4 methods,
script-generated, wired into the manuscript beside the downstream control, and cited in letter items
R1.2/R5.1/R7.5. Converted three PARTIALs into YES, as predicted. The unplanned bonus was the small-AE
contrast, which turns "does the latent space preserve the views" into the sharper claim that
preservation must be *reusable* to matter.

### 4.2 A genuine multi-seed subset run

**Cost: a full re-run of p11+p12 is ~137 GPU-hours (~23 h wall-clock at 6 slots). A defensible
subset is far cheaper:** ETTh1 + Weather × 4 horizons × 3 *real* seeds = 24 runs ≈ 14 GPU-hours.
**Benefit: the only real answer to R1.12/R5.3/R7.9, including a critical item.** Even the subset
changes the response from "we did not do this" to "we verified genuine seed variability on two
datasets and it is consistent with the run-to-run dispersion we report throughout, and we will extend
it". That is a categorically different answer. The seeding code is already fixed and verified, so
this needs queue time, not development. **Second priority, and first if the author can spare GPU
time at all.**

### 4.3 Regenerate the zero-shot table — now second priority

**Cost: 8 transfer pairs, each requiring a source model trained from scratch, ~5 h each.**
**Benefit: converts the last disclosed evidence gap into regenerated evidence.** The urgency dropped
once the inconsistency was removed by scoping (§3.4) — the letter no longer overclaims — but this is
the only block whose numbers a reviewer cannot audit against a per-run record.

### 4.4 Footnote the diverging TimesNet cell — DONE

Excluded in code (`DEGRADED_RUNS`), daggered in the table, explained in caption and prose. Cost one
nominal win, as expected.

### 4.5 A minimal view-corruption sweep

**Cost: a corruption harness (additive noise, missing values at 2–3 rates) plus ~16–24 runs on two
datasets ≈ 10–20 GPU-hours.**
**Benefit: converts R4.6 from NO to YES and strengthens R7.12.** Two reviewers, and it would let the
robustness narrative rest on evidence rather than on an argument by analogy. Middling cost, good
benefit — do it if 4.1–4.4 are done and time remains.

### 4.6 Close the orphaned cells — DONE (by the coordinator)

All six were queued and run. The baseline matrix is complete apart from the deliberate `‡` exclusion
and any cell that was genuinely unproducible under device memory; the probabilistic cells reach full
replication.

### 4.7 Unify the periodicity configuration (audit A2)

**Cost: re-running p11/p12/p15/p15b/p16 ≈ 23 h wall-clock at 6 slots.**
**Benefit: removes the two-configuration awkwardness of §3.3 *and* improves our own headline numbers
by 1.25–2.00%.** Genuinely attractive on the merits — the only reason it is this far down the list is
that it costs more than 4.1–4.6 combined and no reviewer asked for it.

### 4.8 A conformal wrapper on the quantile head

**Cost: low if predictions are retained; currently they are not, so it implies re-running the
probabilistic suite (~10 GPU-hours).**
**Benefit: would let us claim genuine calibration instead of "coverage largely recovered", and would
repair the weak ETTh2 H=192 cell at 0.698.** Turns a hedged contribution into a clean one. Worth
considering if the author wants to strengthen the paper's remaining headline claim rather than only
defend against objections.

### Explicitly NOT recommended

- **A longer training budget for the baselines** (R1.9/R3.4). Expensive, and the likely outcome is
  that the strong baselines improve more than we do, making our position worse. The equal-budget
  protocol with disclosure is the better ground to stand on.
- **Any further claim-strengthening without new measurement.** The revision's credibility now rests
  on the match between its claims and its evidence. That is our main asset with R3.7, R7.10 and the
  editor, and it should not be spent.

---

## 5. Bottom line for the author

This iteration bought a real improvement for very little compute. Three reviewers' requests (R1.2,
R5.1, R7.5) went from PARTIAL to YES on the strength of a CPU-only measurement that took under three
minutes; the self-contradiction over zero-shot — the thing a careful reviewer was most likely to catch
in our own text — is gone; data hygiene is now symmetric between our runs and a competitor's, which
protects R7.10 where we are strongest; and the experimental matrix is complete. Tally improved from
YES 33 / PARTIAL 22 / NO 5 to **YES 38 / PARTIAL 17 / NO 5**, and my estimate of eventual acceptance
from 30–35% to **45–50%**.

The exposure is now concentrated in one place. **R1.12, R5.3 and R7.9 asked for seed variability and
we are still declining, in writing, on an item one reviewer marked critical.** No amount of further
scoping helps; only running it does, and a defensible subset is roughly 14 GPU-hours (ETTh1 + Weather
× 4 horizons × 3 real seeds). The seeding code is fixed and verified, so this is queue time rather
than development. **If any GPU time can be found before resubmission, spend it here.** After that, the
ranked list is: regenerate zero-shot (§4.3), then a minimal corruption sweep for R4.6/R7.12 (§4.5),
then the conformal wrapper (§4.8) if the author wants to strengthen the remaining headline claim
rather than only defend against objections.

Two judgements remain genuinely the author's and I have not pre-empted them: whether the claim set is
strong enough for this venue now that the accuracy claim is withdrawn (§3.2), and whether to delete
the textual-conditioning channel, which the evidence says earns nothing for a frozen 109.5M-parameter
forward pass. Both are recorded in `AUTHOR_DECISIONS.md`.
