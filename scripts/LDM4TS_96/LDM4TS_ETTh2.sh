export CUDA_VISIBLE_DEVICES=7
model_name=LDM4TS
seq_len=96

for pred_len in 96 192 336 720; do

python -u run_ldm.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh2.csv \
  --model_id ETTh2_${seq_len}_${pred_len} \
  --model $model_name \
  --data ETTh2 \
  --features M \
  --seq_len ${seq_len} \
  --label_len 48 \
  --pred_len ${pred_len} \
  --e_layers 2 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des 'Exp' \
  --learning_rate 0.002 \
  --itr 3 
done