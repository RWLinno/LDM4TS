#!/bin/bash
# Watchdog: keep the unified scheduler alive. If it dies (session reap, OOM, etc.),
# respawn it. Scheduler is idempotent (skips completed jobs), so respawning resumes safely.
source /root/miniconda3/etc/profile.d/conda.sh && conda activate LDM4TS
source /Knowin/demo/weilinruan/LDM4TS_IF_work/.secrets.env
cd /Knowin/demo/weilinruan/LDM4TS_IF_work/code_working
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0,1

Q=experiments_runner/queue_remaining.jsonl
# Limit per-job CPU threads: with several packed jobs, torch's default intra-op thread pool
# (one per core) thrashes. 8 threads/job keeps 8 jobs well within 128 cores.
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
log() { echo "[$(date +%m-%d_%H:%M:%S)] $*" >> /root/exp_watchdog.log; }

log "watchdog started"
while true; do
  # count remaining (not-done) jobs by checking evidence files
  if [ -f /root/exp_all_done.flag ]; then log "all done flag set, exiting"; break; fi
  if ! pgrep -f "scheduler.py --queue $Q" >/dev/null; then
    log "scheduler not running -> (re)launching"
    setsid nohup python experiments_runner/scheduler.py --queue "$Q" --gpus 0,1 \
      --slots_per_gpu "${SLOTS:-1}" >> /root/sched_watch.log 2>&1 < /dev/null &
    sleep 20
  fi
  sleep 60
done
