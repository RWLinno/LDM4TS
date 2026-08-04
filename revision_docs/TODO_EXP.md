# TODO_EXP.md — Experiment Board

Live experiment kanban. Updated as jobs progress. Machine status in
`experiments_runner/STATUS.json`; per-run evidence in `experiments_runner/runs/<exp_id>/`.

GPUs: 2x A800-80GB, both saturated (1 job/GPU). Author authorized full-throttle (2026-08-04).
Seeds for main tables: 3 (D4.2). Deadline: 2026-09-25.

Legend: [ ] queued  [~] running  [x] done  [!] failed  [>] needs-code (blocked on implementation)

---

## P0 — Method-defining (RUN FIRST)

### P0.1 full-path main run (ETTh1+Weather, 4 horizons, seed 1) — LAUNCHED
Queue: queue_p01.jsonl (8 jobs). Reviewers R1.6/R1.7/R7.2.
- [~] p01_ETTh1_pl96_s1
- [~] p01_ETTh1_pl192_s1
- [ ] p01_ETTh1_pl336_s1
- [ ] p01_ETTh1_pl720_s1
- [ ] p01_Weather_pl96_s1
- [ ] p01_Weather_pl192_s1
- [ ] p01_Weather_pl336_s1
- [ ] p01_Weather_pl720_s1

### P0.2 objective control (prediction-only confirmed D0.5) — folded into P0.1/ablation
Prediction-only is already the implemented objective. Contrast vs without_ldm captured in
the ablation matrix. No separate large run needed unless author wants a joint-loss variant.

### P0.3 VAE 4-way control (frozen/trainable/TS-AE/direct) — [>] NEEDS CODE
Requires new VAE-variant switch in model. Implementing in parallel. Reviewers R1.2/R5.1/R7.5.

### P0.4 TC control (BERT/numeric-text/numeric-MLP/no-TC) + leakage audit — [>] NEEDS CODE
Requires numeric-MLP conditioning variant + numeric-only-text prompt. Reviewers R1.3/R4.8/R7.7.

---

## P1 — Reviewer-driven core (queued after P0 checkpoint)

- P1.1 main tables, 3 seeds, 6 datasets, 4 horizons (queue_p11.jsonl, ~66 jobs) — [ ] pending author P0 sign-off
- P1.2 regenerate few-shot (R7.8) — [ ] pending
- P1.3 view selection (7 views/combos) — [>] needs view-config
- P1.4 gate diagnostics + view corruption — [>] needs gate logging + corruption hook
- P1.5 probabilistic (CRPS/QICE/coverage/reliability/NLL) + NsDiff rerun — [>] needs metrics wiring
- P1.6 baseline fairness rerun (VisionTS/VisionTS++/iTransformer/TimeMixer/TimeXer) — [>] needs baselines
- P1.7 efficiency profiling — [>] needs profiler hook
- P1.8 cross-dataset ablation — [ ] pending
- P1.9 input-length study (512 vs 96) — [ ] pending

## P2 — All in scope (D4.3), budget permitting

- P2.1 robustness suite (missing/noise/outliers/irregular/cross-domain) — [>] needs corruption harness
- P2.2 fusion taxonomy — [>] needs fusion variants
- P2.3 TS-FM zero-shot refs (Chronos-2/Moirai) — [>] needs HF FM integration
- P2.4 ViTime baseline — [>] needs weights (Google Drive blocked; seek HF mirror)

---

## Acceptance checkpoints (验收点)

I will notify you for acceptance at these milestones:

1. **验收点 1 — P0.1 完成** (~8 runs, ETTh1+Weather full model): sanity that repaired
   full model trains sensibly across horizons, with evidence records + invariant checks.
2. **验收点 2 — P0.3+P0.4 完成** (VAE + TC controls): answers the frozen-VAE and
   text-conditioning reviewer concerns with controlled experiments.
3. **验收点 3 — P1.1 完成** (main tables, 3 seeds, all datasets): the headline
   multi-seed mean±std tables (R1.12/R5.3/R7.9).
4. **验收点 4 — P1.5 完成** (probabilistic): CRPS/QICE/coverage/reliability + NsDiff.
5. **验收点 5 — all P1 + P2 complete**: full evidence base for the revision.

Between checkpoints I run continuously on both GPUs. Board + STATUS.json reflect live state.

## Progress log

- 2026-08-04 16:02: P0.1 launched on GPU 0+1 (8 jobs). Full config d_model=128, 10 epochs,
  inference_steps=20, seed=1.
