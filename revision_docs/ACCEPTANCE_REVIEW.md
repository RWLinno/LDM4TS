# ACCEPTANCE_REVIEW.md — will this revision be accepted?

Date: 2026-08-13. Manuscript INFFUS-D-26-03131 (Information Fusion), major revision.
Assessed against: the final `paper_working/revised` manuscript (42pp), `revision_docs/response_letter.tex`
(17pp, 60 items), the experimental record (497 usable runs) and `EXPERIMENT_AUDIT.md`.

**This document is for the author only.** It is deliberately adversarial: I have tried to read each
item as the reviewer who wrote it would, assuming they will re-read their own comment, look for the
specific thing they asked for, and notice when they got something adjacent instead. Where our answer
is good I say so, but the value here is in the failures.

---

## 1. Headline assessment

**Probability of acceptance without a further revision round: very low (<5%).** Seven reviewers, 60
items, and several items were answered by narrowing a claim rather than by producing the evidence
requested. No reviewer set is likely to wave that through in one pass.

**Most likely outcome: a second major revision (≈40%), with rejection a comparable risk (≈45%), and
eventual acceptance after one or two further rounds at ≈30–35% overall.**

The reasoning behind those numbers:

- **In our favour.** The revision is unusually transparent and it does real work. Four items are
  answered about as well as they can be: R7.8 (the impossible metric values — regenerated, invariant
  asserted per run, 0 violations in 494 runs), R7.10 (baseline fairness — we retrained seven baselines
  ourselves and then reported that our own ranking claim fails), R3.2/R7.11 (we found our own
  calibration failure and fixed it), and R3.5/R1.5 (the fusion-operator study, which is the strongest
  positive result in the paper). Reviewers who asked hard questions and got honest, self-damaging
  answers frequently soften. R7 in particular gets solid answers on 7 of its 14 items.
- **Against us.** Three reviewers (R1.12, R5.3, R7.9 — the last marked critical) asked for seed
  variability, and we are telling them we did not do it. Two reviewers (R4.6, R7.12) asked for
  robustness experiments that do not exist. Three reviewers (R1.2, R5.1, R7.5) asked for
  reconstruction error and got downstream MSE. And the paper now claims no accuracy advantage at all,
  which forces the reviewers to decide whether what remains is a contribution.
- **The structural risk.** A revision that withdraws its headline claim invites the question *why was
  it claimed in the first place*. Editors sometimes read that as evidence the original submission was
  oversold, and that judgement operates independently of how well the individual items are answered.
  Our best defence is that the withdrawal is self-generated and documented; our exposure is that it is
  extensive.

**The single highest-value action is not more experiments in general — it is the VAE reconstruction
error table (§4, item 1). It is nearly free, requires no training, and closes three reviewers'
requests that are currently all answered with the wrong quantity.**

---

## 2. Item-by-item verdict

Legend: **YES** = the reviewer is likely satisfied. **PARTIAL** = they got something related but not
what they asked for, and may push back. **NO** = the request is not met.

Tally: **YES 33, PARTIAL 22, NO 5.**

### Reviewer 1 (12 items) — YES 6, PARTIAL 5, NO 1

| Item | Verdict | Why, read as R1 would read it |
|------|---------|-------------------------------|
| R1.1 eight transforms claimed, three used; complementarity intuitive | **PARTIAL** | The count is fixed and a leave-one-view-out study now exists, which is more than we had. But R1 asked why *these three*, and a leave-one-out on the chosen triplet does not answer that — it never compares SEG/GAF/RP against STFT, wavelet, Mel or MTF. We say we did not evaluate them. That is honest and it is also exactly the gap R1 identified. Expect: "the choice of views is still not justified." |
| R1.2 no evidence the frozen image VAE preserves temporal structure | **PARTIAL** | We ran the frozen/fine-tuned/TS-AE/direct control, which is good. But R1 asked for **reconstruction error**, and we report downstream forecasting MSE. A reviewer who wanted to know whether the latent space preserves temporal structure will note that we measured something else, and that the control is a single run per cell on two datasets. |
| R1.3 textual conditioning described as semantic but is numeric | **YES** | Four-way control, we concede the point fully, and we go further than asked by reporting that removing the channel entirely is statistically indistinguishable. Hard to argue with a response that concedes. |
| R1.4 zero-shot prompt construction / leakage | **PARTIAL** | The code-level answer is sound (observed-window statistics only, plus an invariance test on the future placeholder). The weakness is that **no zero-shot runs exist in the record**, so the zero-shot table R1 is asking about is the unreproduced original. If R1 connects those two facts, this becomes a serious problem. |
| R1.5 gate values / distribution never shown | **PARTIAL** | We substituted a different and arguably better experiment (operator comparison + branch isolation), and it is our best result. But R1 asked for the **distribution of gate values across datasets and horizons**, and we do not provide it. Substituting an experiment is a legitimate move only if the reviewer agrees it answers the underlying question; some will, some will say "I asked to see the gate values." |
| R1.6 Section 3.3 MSE vs Algorithm 1 joint loss | **YES** | Contradiction removed, one objective stated once, and we explain that the denoiser is trained through the forecasting loss. |
| R1.7 freeze_ldm=True vs trainable denoiser | **YES** | Parameter-level freeze map with counts. Clean. |
| R1.8 inconsistent dataset descriptions | **YES** | Corrected, with roles and provenance stated. Minor item, fully closed. |
| R1.9 uniform 10-epoch budget may under-train strong baselines | **PARTIAL** | We equalise the budget and disclose it, but R1's concern is that 10 epochs is *insufficient*, and equalising an inadequate budget does not answer that. Worse, our own record contains a baseline that diverged under this budget (`p16_ETTh1_TimesNet_pl720`, reported MSE 0.9974 while its epoch-1 test loss was 0.5459). If R1 spots that, our comparison looks like it flatters us on at least one cell. |
| R1.10 "ETTm1 → ETTh1" should be ETTh2 | **YES** | Fixed; the table values were already right. |
| R1.11 ablation only on Weather | **PARTIAL** | Now two datasets, which is the right direction. But the fusion and lookback studies are one run per cell and the view study two, so "multi-dataset *and* replicated" is only half met. |
| R1.12 single runs, no variability or significance | **NO** | This is the item that most endangers the paper. R1 asked for standard deviations over seeds. We provide three repeated runs of one identical configuration, and we tell them plainly that `--seed` had no effect and the dispersion is non-determinism. We fixed the code but did not re-run. Any reviewer reading the appendix gets the message that their request was understood and declined. Honest, but not satisfied. |

### Reviewer 2 (1 item) — YES 1

| Item | Verdict | Why |
|------|---------|-----|
| R2.1 minor revision | **YES** | We thank them and volunteer that the revision turned out larger than minor. No risk. |

### Reviewer 3 (9 items) — YES 5, PARTIAL 4

| Item | Verdict | Why |
|------|---------|-----|
| R3.1 "multi-source" is really multi-representation | **YES** | Title and framing changed to single-origin multi-view, and related work now explicitly separates our setting from the multi-sensor literature it cites. This is precisely what was asked. |
| R3.2 probabilistic evidence does not support "calibrated" | **YES** (with a caveat) | We independently found the failure they suspected (mean PICP@90 0.0619 against 0.90), diagnosed the mechanism, added an explicit quantile objective, and report the fix. Caveat: post-fix coverage is mean 0.812 with a worst cell at 0.698, so a strict reader can say the intervals are *still* miscalibrated. We say so ourselves, which is the best available position. |
| R3.3 sampled distribution not shown to match the true conditional | **PARTIAL** | We report coverage/width/reliability/NLL and explicitly limit claims to empirical diagnostics. We do not demonstrate distributional correctness, because we cannot. R3 may accept the scoping or may regard the question as unanswered. |
| R3.4 fairness of the 10-epoch protocol | **PARTIAL** | Same exposure as R1.9. |
| R3.5 ablation should validate the fusion mechanism, not just remove modules | **YES** | This is the item we answer best. Varying the *operator* while holding information constant is exactly the requested design, and the effect is large ($2$–$6\%$) and replicates across datasets. |
| R3.6 literature review is partial and uncritical | **YES** | Rewritten with a gap statement, de-clustered citations, and an explicit contrast with the closest family. Judgement call, but likely accepted. |
| R3.7 claims stronger than the evidence | **YES** | We removed or qualified every flagged claim and added a statement of what we did not run. This is the item where our transparency pays off most directly. |
| R3.8 complete objective in the main text | **YES** | Done, and consistent with the pseudo-code. |
| R3.9 six versus eight zero-shot scenarios | **PARTIAL** | The count is reconciled in prose and the reason for the discrepancy stated. But the zero-shot table itself was never regenerated, so the numbers R3 is being asked to trust are the originals, which we elsewhere describe as unreproducible. That inconsistency is visible from our own text. |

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

### Reviewer 5 (4 items) — YES 1, PARTIAL 3

| Item | Verdict | Why |
|------|---------|-----|
| R5.1 justify the frozen VAE, compare with fine-tuning | **PARTIAL** | The fine-tuning comparison exists and is clean (frozen ≈ fine-tuned). The justification half is weaker: no reconstruction error, single run per cell, two datasets. |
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

### Reviewer 7 (14 items) — YES 8, PARTIAL 4, NO 2

| Item | Verdict | Why |
|------|---------|-----|
| R7.1 "multi-source" not justified | **YES** | As R3.1. |
| R7.2 forecasting mechanism unclear (masked future vs Alg 1) | **YES** | The incorrect wording is gone, dimensions given, leakage tested. Directly responsive. |
| R7.3 inconsistent mathematical definitions | **YES** | RP/GAF definitions and the forward-process notation unified and matched to the implementation. |
| R7.4 Appendix I theoretical claims unsupported | **YES** | Withdrawn, with a stated reason for each (the transforms are not isometries and discard the window's level; the information inequality fails when representations share information). Choosing removal over informal restatement is what R7 asked for. |
| R7.5 frozen VAE and latent scaling not justified | **PARTIAL** | Same reconstruction-error gap as R1.2/R5.1. The scaling factor is now stated as the pretrained model's standard constant, which is adequate; the preservation argument is not. |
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

### 3.4 The zero-shot table was never regenerated (R1.4, R3.9)

We state that the original tables could not be reproduced from the original artefacts and that we
regenerated everything from scratch — but there are **no zero-shot runs in the record**, so the
zero-shot table is an original that our own text implies is unverifiable. The two statements sit
uneasily together, and a reviewer comparing them can reasonably ask which tables were actually
regenerated. This is the largest internal inconsistency remaining in the submission.

### 3.5 Robustness has no experiments (R4.6, R7.12)

Two reviewers asked; we narrowed the claim instead. The adjacent-evidence argument (view-zeroing as
maximal corruption; the temporal-only row as a fallback bound) is decent and I would deploy it, but a
reviewer who wants a corruption sweep will note that they asked for one and did not get one.

### 3.6 Reconstruction error, asked by three reviewers, still not measured (R1.2, R5.1, R7.5)

All three framed the frozen-VAE question in terms of whether the latent space *preserves temporal
structure*, and reconstruction error is the direct measurement. We answer with downstream forecasting
MSE, which is informative but is a different quantity. See §4.1 — this is cheap to fix and it is the
single best cost/benefit action available.

### 3.7 A diverging baseline in our comparison table (audit A8)

`p16_ETTh1_TimesNet_pl720` reports MSE 0.9974 while its epoch-1 test loss was 0.5459: a
validation-selection failure, not the method's capability. It currently sits in our table as
TimesNet's honest result and inflates our win count against TimesNet. If a reviewer familiar with
TimesNet notices a number nearly 2x the expected value, our whole "we retrained everything fairly"
position takes damage at precisely the point where it is strongest (R7.10). Footnoting it costs us
one win; leaving it risks the credibility of the entire table. **I recommend footnoting it** — see
D7.7 in `AUTHOR_DECISIONS.md`, which I left open rather than deciding unilaterally.

---

## 4. What to do next, ranked by cost/benefit

### 4.1 VAE reconstruction error table — DO THIS FIRST

**Cost: hours, no training, no GPU contention.** Encode the SEG/GAF/RP views of held-out windows
through the frozen VAE, decode, and report per-view reconstruction MSE/SSIM, optionally against a
fine-tuned VAE and the time-series autoencoder for contrast. No model training is required; this is a
forward pass through a frozen encoder-decoder.
**Benefit: closes the specific request of three reviewers (R1.2, R5.1, R7.5), one of whom is R7.**
It converts three PARTIALs into three likely YESes for a fraction of a GPU-day. Nothing else on this
list has a comparable ratio.

### 4.2 A genuine multi-seed subset run

**Cost: a full re-run of p11+p12 is ~137 GPU-hours (~23 h wall-clock at 6 slots). A defensible
subset is far cheaper:** ETTh1 + Weather × 4 horizons × 3 *real* seeds = 24 runs ≈ 14 GPU-hours.
**Benefit: the only real answer to R1.12/R5.3/R7.9, including a critical item.** Even the subset
changes the response from "we did not do this" to "we verified genuine seed variability on two
datasets and it is consistent with the run-to-run dispersion we report throughout, and we will extend
it". That is a categorically different answer. The seeding code is already fixed and verified, so
this needs queue time, not development. **Second priority, and first if the author can spare GPU
time at all.**

### 4.3 Regenerate the zero-shot table

**Cost: 8 transfer pairs, no training of new models if the transfer protocol reuses trained source
models; otherwise ~8–24 GPU-hours.**
**Benefit: removes the largest internal inconsistency in the submission (§3.4) and firms up R1.4 and
R3.9.** It also lets the letter say "every table was regenerated" without qualification, which is
currently not true.

### 4.4 Footnote the diverging TimesNet cell

**Cost: one sentence, or ~3 GPU-hours to re-run it.**
**Benefit: protects R7.10, our strongest answer, from a credibility attack (§3.7).** Cheapest
risk-reduction on the list. It costs us one win in the count, which is the right trade.

### 4.5 A minimal view-corruption sweep

**Cost: a corruption harness (additive noise, missing values at 2–3 rates) plus ~16–24 runs on two
datasets ≈ 10–20 GPU-hours.**
**Benefit: converts R4.6 from NO to YES and strengthens R7.12.** Two reviewers, and it would let the
robustness narrative rest on evidence rather than on an argument by analogy. Middling cost, good
benefit — do it if 4.1–4.4 are done and time remains.

### 4.6 Close the eight orphaned cells

**Cost: ~7 GPU-hours at current concurrency; they need a queue, since the scheduler will not pick
them up.**
**Benefit: removes five permanent holes from the baseline table and lifts three probabilistic cells
from two runs to three.** Cosmetic relative to the items above, but cheap, and table holes invite
questions.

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

The revision does the hard, unglamorous work well: the numbers are clean, the pipeline is auditable,
the two conclusion-changing findings were self-generated, and the fusion-mechanism evidence is
genuinely good and squarely on this venue's topic. If the reviewers grade on integrity and on
responsiveness, we are in decent shape.

The exposure is concentrated in three places: a request from three reviewers (seeds) that we declined
in writing; two reviewers' robustness experiments that do not exist; and the question of whether the
remaining claim set is a contribution once the accuracy claim is withdrawn. Items 4.1 through 4.4
address the first, third and fourth of the top risks for roughly one GPU-day in total, and 4.1 alone
is close to free. **My recommendation: do 4.1 and 4.4 regardless, do 4.2 at whatever scale the GPU
budget allows, and treat 4.3 as necessary before the paper goes out again**, because the zero-shot
inconsistency is one a careful reviewer will find in our own text.
