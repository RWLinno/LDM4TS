export CUDA_VISIBLE_DEVICES=2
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
  --data_path ETTh2.csv \
  --model_id ETTh2_$seq_len'_'$pred_len \
  --model $model_name \
  --data ETTh2 \
  --features M \
  --seq_len $seq_len \
  --label_len 48 \
  --pred_len $pred_len \
  --e_layers 2 \
  --enc_in 7 \
  --expand 2 \
  --d_conv 4 \
  --c_out 7 \
  --des 'Exp' \
  --periodicity 24 \
  --d_fusion  $d_fusion \
  --d_model $d_model \
  --itr 3 \
  --batch_size 16 \

done
