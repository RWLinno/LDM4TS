export CUDA_VISIBLE_DEVICES=1
model_name=LDM4TS
d_model=256
fusion_dim=256

for seq_len in 96 192 336 512 720 1024
do

for pred_len in 96 192 336 720
do

python -u run_ldm.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/weather/ \
  --data_path weather.csv \
  --model_id weather_96_96 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len $seq_len \
  --label_len 48 \
  --pred_len $pred_len \
  --factor 3 \
  --enc_in 21 \
  --dec_in 21 \
  --c_out 21 \
  --d_model $d_model \
  --gate_dim $fusion_dim \
  --des 'Exp' \
  --itr 1

done
done