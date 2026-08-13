#!/bin/bash
# A1 seed-plumbing verification (audit A1 / OPTIMIZATION_LOG O6).
# Four tiny GPU runs: seeds 1, 2, 1, 1. Different seeds must give a different epoch-1
# train loss; the same seed must reproduce closely. Cheap gate before any re-run.
source /root/miniconda3/etc/profile.d/conda.sh && conda activate LDM4TS
source /Knowin/demo/weilinruan/LDM4TS_IF_work/.secrets.env
cd /Knowin/demo/weilinruan/LDM4TS_IF_work/code_working
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8

OUT=/root/seedver
mkdir -p $OUT

run_one() {
  local tag=$1 seed=$2
  python run_ldm.py --task_name long_term_forecast --is_training 1 \
    --model_id seedver_${tag} --model LDM4TS --data ETTh1 \
    --root_path ./dataset/ETT-small/ --data_path ETTh1.csv --features M \
    --seq_len 96 --label_len 48 --pred_len 24 \
    --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 32 --d_ldm 256 --d_fusion 256 --e_layers 2 --n_heads 2 \
    --train_epochs 1 --batch_size 32 --num_workers 1 --itr 1 --des SEEDVER \
    --output_type full --inference_steps 20 --periodicity 24 \
    --seed ${seed} > $OUT/${tag}.log 2>&1
  echo "exit=$? tag=${tag} seed=${seed}" >> $OUT/summary.txt
}

run_one s1a 1 &
run_one s2a 2 &
run_one s1b 1 &
run_one s1c 1 &
wait
echo DONE >> $OUT/summary.txt
