#!/bin/bash
# Resume chain: P0.1 already complete. Run P0.3, P0.4 (fixed model_ids), then P1.1.
source /root/miniconda3/etc/profile.d/conda.sh && conda activate LDM4TS
source /Knowin/demo/weilinruan/LDM4TS_IF_work/.secrets.env
cd /Knowin/demo/weilinruan/LDM4TS_IF_work/code_working
export TOKENIZERS_PARALLELISM=false
log() { echo "[$(date +%H:%M:%S)] $*"; }

for Q in p03 p04 p11; do
  log "starting queue $Q"
  python experiments_runner/scheduler.py --queue experiments_runner/queue_${Q}.jsonl --gpus 0,1 \
    > /root/sched_${Q}.log 2>&1
  log "queue $Q finished"
done
log "ALL QUEUES DONE"
touch /root/exp_chain_done.flag
