#!/bin/bash
# Chain the LDM4TS experiment queues in priority order across both GPUs.
# Waits for the currently-running P0.1 scheduler to finish, then runs P0.3, P0.4, P1.1.
source /root/miniconda3/etc/profile.d/conda.sh && conda activate LDM4TS
source /Knowin/demo/weilinruan/LDM4TS_IF_work/.secrets.env
cd /Knowin/demo/weilinruan/LDM4TS_IF_work/code_working
export TOKENIZERS_PARALLELISM=false

log() { echo "[$(date +%H:%M:%S)] $*"; }

# 1) wait for the P0.1 scheduler (already running) to finish
log "waiting for P0.1 scheduler to finish..."
while pgrep -f "scheduler.py --queue experiments_runner/queue_p01.jsonl" >/dev/null; do sleep 30; done
log "P0.1 done."

for Q in p03 p04 p11; do
  log "starting queue $Q"
  python experiments_runner/scheduler.py --queue experiments_runner/queue_${Q}.jsonl --gpus 0,1 \
    > /root/sched_${Q}.log 2>&1
  log "queue $Q finished"
done
log "ALL QUEUES DONE"
touch /root/exp_chain_done.flag
