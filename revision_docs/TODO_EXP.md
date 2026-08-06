# TODO_EXP.md — Experiment Board

Live experiment kanban. Updated as jobs progress. Machine status in
`experiments_runner/STATUS.json`; per-run evidence in `experiments_runner/runs/<exp_id>/`.

GPUs: 2x A800-80GB, both saturated (1 job/GPU). Author authorized full-throttle (2026-08-04).
Seeds for main tables: 3 (D4.2). Deadline: 2026-09-25.

Legend: [ ] queued  [~] running  [x] done  [!] failed  [>] needs-code (blocked on implementation)

---

## P0 — Method-defining (RUN FIRST)

### P0.1 full-path main run (ETTh1+Weather, 4 horizons, seed 1) — [x] COMPLETE (8/8)
Results in P0_RESULTS.md. All MAE<=sqrt(MSE); sensible/competitive. Sanity PASS.
- [x] all 8 jobs done (ETTh1 & Weather x {96,192,336,720}).

### P0.2 objective control (prediction-only confirmed D0.5) — folded into P0.1/ablation
Prediction-only is already the implemented objective. Contrast vs without_ldm captured in
the ablation matrix. No separate large run needed unless author wants a joint-loss variant.

### P0.3 VAE 4-way control (frozen/trainable/ts_ae/direct) — [~] RERUNNING
Queue: queue_p03.jsonl (8 jobs). Reviewers R1.2/R5.1/R7.5. First run hit a checkpoint-collision
bug (shared model_id); fixed (unique model_id per variant, commit 3c38fad), relaunched clean.

### P0.4 TC control (bert/numeric_text/numeric_mlp/none) — CODE DONE, QUEUED
Queue: queue_p04.jsonl (8 jobs, ETTh1+Weather x 4 modes). Reviewers R1.3/R4.8/R7.7.
numeric_mlp bypasses BERT (gradient verified); prompts use observed window only (R1.4 no leakage).
Auto-runs after P0.3.

---

## P1 — Reviewer-driven core (queued after P0 checkpoint)

- P1.1 main tables, 3 seeds, 9 datasets, 4 horizons (queue_p11.jsonl, 108 jobs) — QUEUED (auto after P0.4)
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

## PERF BREAKTHROUGH (2026-08-06): VE vectorized -> P1.1 7.8d -> 1.3d

Root cause of slowness was the visual encoding (SEG/GAF/RP), NOT BERT: GAF looped over B*D,
RP over B, SEG over D. Vectorized all three (commit). Measured: ETTh1 epoch 243s->70s (~3.5x
end-to-end); VE itself 40-230x. Revised remaining-P1.1 estimate: ~1.3 wall-days on 2 GPUs
(Traffic 90h->11h, ECL 48h->7h, Weather 17h->3h). This is why we optimize code before cutting
experiments. Restarted the pipeline so all new jobs use the fast VE.

## DISK (2026-08-06): auto-cleanup deployed

Each checkpoint was 769MB (frozen BERT+VAE saved); runner now deletes each job's own checkpoint
after evidence is recorded. checkpoints/ stays <2GB. 41GB free maintained.

## RESILIENCE NOTE (2026-08-06)

Experiment processes were killed twice by the environment (high load / external cleanup;
same phenomenon that deleted files earlier). Recovery: scheduler is idempotent (skips jobs
whose evidence.yaml shows completed), so relaunching resumes safely. Now run DETACHED via
`setsid nohup ... < /dev/null` to survive session/parent death. Single unified scheduler over
queue_remaining.jsonl (p04-last + p11) across GPUs 0,1 — no double-scheduling race.
Live log: /root/sched_remaining.log ; state: experiments_runner/STATUS.json.

## P0 STATUS: COMPLETE (validated) — 验收点1 ready

- P0.1 (8/8), P0.3 (8/8), P0.4 (8/8 after last rerun). Findings in P0_RESULTS.md:
  * VAE: frozen == trainable >= ts_ae/direct (frozen VAE preserves structure; R1.2/R5.1/R7.5).
  * TC: bert ~= numeric ~= none, BERT marginally weakest (text adds little; R1.3/R7.7).
- Paper edits applied + compiles (34pp): X-only (R7.2), MSE-only (R1.6/R3.8), TC tempered (R1.3).

## Writing progress (parallel to experiments)

- Response letter draft for ALL 60 items: RESPONSE_LETTER_DRAFT.md (+_part2). Code-verified/
  decided items DRAFTED (R1.4,1.6,1.7,1.10,2.1,3.8,3.9,4.1,4.8,5.1,7.2,7.6,7.13,R6.*); rest
  marked [EVIDENCE PENDING] tied to their PID.
- Revised paper: paper_working/revised/. Method edits applied: X-only framing (R7.2/D0.3),
  MSE-only objective (R1.6/R3.8/D0.5). Tracked copy in revision_docs/paper_edits/.
- P1.5 probabilistic metrics implemented (coverage/width, reliability, NLL) + validated.

## Progress log

- 2026-08-04 16:02: P0.1 launched on GPU 0+1 (8 jobs). Full config d_model=128, 10 epochs,
  inference_steps=20, seed=1.
- 2026-08-04 16:1x: implemented P0.3 VAE 4-way + P0.4 TC 4-way control variants; validated
  all 8 variants (forward + numeric_mlp gradient). Queues p03/p04/p11 generated.
- 2026-08-04 16:1x: launched exp_chain.sh (auto P0.1 -> P0.3 -> P0.4 -> P1.1 on both GPUs).
  Total queued: 8 (P0.1) + 8 (P0.3) + 8 (P0.4) + 108 (P1.1) = 132 runs.
- Running unattended. Board reflects planned pipeline; STATUS.json = live machine state.
- 2026-08-05 ~12:15: P0.1 COMPLETE (8/8, valid). P0.3 first run INVALID (checkpoint-collision
  bug: variants shared model_id). Stopped chain, fixed model_id uniqueness (3c38fad), deleted
  contaminated P0.3/P0.4 runs, relaunched chain P0.3->P0.4->P1.1. P0.1 results -> P0_RESULTS.md.
