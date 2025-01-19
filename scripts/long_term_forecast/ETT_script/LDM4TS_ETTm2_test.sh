export CUDA_VISIBLE_DEVICES=0
model_name=LDM4TS
seq_len=512
d_fusion=64
d_model=128

for pred_len in 96 192 336 720
do

python -u run_ldm.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm2.csv \
  --model_id ETTm2_$pred_len'_'$pred_len \
  --model $model_name \
  --data ETTm2 \
  --features M \
  --seq_len $pred_len \
  --pred_len $pred_len \
  --e_layers 2 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des 'Exp' \
  --periodicity 96 \
  --gate_dim $d_fusion \
  --d_model $d_model \
  --learning_rate 0.001 \
  --itr 3

done