#!/bin/bash
# Watchdog for the P1.1-S genuine multi-seed re-run (audit A1 / OPTIMIZATION_LOG O6).
# Background processes in this environment get reaped repeatedly; the scheduler is idempotent
# (skips runs whose evidence.yaml says completed), so respawning it always resumes safely.
#
# Deliberately separate from exp_watchdog.sh: its own queue, its own STATUS board and its own
# done-flag, so it cannot interfere with the scheduler still draining queue_gap.jsonl.
source /root/miniconda3/etc/profile.d/conda.sh && conda activate LDM4TS
source /Knowin/demo/weilinruan/LDM4TS_IF_work/.secrets.env
cd /Knowin/demo/weilinruan/LDM4TS_IF_work/code_working
export TOKENIZERS_PARALLELISM=false

Q=${Q:-experiments_runner/queue_p11s.jsonl}
GPUS=${GPUS:-0}
SLOTS=${SLOTS:-2}
STATUS=${STATUS:-experiments_runner/STATUS_p11s.json}
FLAG=${FLAG:-/root/p11s_all_done.flag}
# One job's intra-op pool must not span all 128 cores: with several packed jobs the default
# (one thread per core) thrashed and made runs ~8x slower.
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
log() { echo "[$(date +%m-%d_%H:%M:%S)] $*" >> /root/p11s_watchdog.log; }

log "watchdog started (queue=$Q gpus=$GPUS slots=$SLOTS)"
while true; do
  if [ -f "$FLAG" ]; then log "done flag set, exiting"; break; fi
  if ! pgrep -f "scheduler.py --queue $Q" >/dev/null; then
    log "scheduler not running -> (re)launching"
    setsid nohup python experiments_runner/scheduler.py --queue "$Q" --gpus "$GPUS" \
      --slots_per_gpu "$SLOTS" --status "$STATUS" --done_flag "$FLAG" \
      >> /root/p11s_sched.log 2>&1 < /dev/null &
    sleep 20
  fi
  # Disk guard on the filesystem that actually holds the checkpoints (~769MB each).
  # run_experiment.py deletes each job's own checkpoint after recording evidence; if free
  # space still falls below 20G something is leaking, so pause rather than fill the disk.
  FREE=$(df -BG --output=avail checkpoints | tail -n1 | tr -dc '0-9')
  if [ -n "$FREE" ] && [ "$FREE" -lt 20 ]; then
    log "LOW DISK: ${FREE}G free on / -> pausing (not killing running jobs)"
    sleep 300
  fi
  sleep 60
done
