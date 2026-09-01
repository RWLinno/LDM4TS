export CUDA_VISIBLE_DEVICES=7
model_name=LDM4TS
seq_len=96

d_ldm=256
d_fusion=256
d_model=64

for pred_len in 96 192 336 720; do

python -u run_ldm.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/exchange_rate/ \
  --data_path exchange_rate.csv \
  --model_id Exchange_${seq_len}_${pred_len} \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len ${seq_len} \
  --label_len 48 \
  --pred_len ${pred_len} \
  --e_layers 2 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 8 \
  --dec_in 8 \
  --c_out 8 \
  --d_ldm $d_ldm \
  --d_fusion $d_fusion \
  --d_model $d_model \
  --des 'Exp' \
  --itr 2

done