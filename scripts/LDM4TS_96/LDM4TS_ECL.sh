export CUDA_VISIBLE_DEVICES=1
model_name=LDM4TS
seq_len=96
d_model=256
d_fusion=256
unet_layers=3
image_size=128

for pred_len in 96 192 336 720; do

python -u run_ldm.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/electricity/ \
  --data_path electricity.csv \
  --model_id ECL_${seq_len}_${pred_len} \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len ${seq_len} \
  --label_len 48 \
  --pred_len ${pred_len} \
  --e_layers 2 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 321 \
  --dec_in 321 \
  --c_out 321 \
  --des 'Exp' \
  --itr 3 \
  --d_model $d_model \
  --d_fusion $d_fusion \
  --unet_layers $unet_layers \
  --image_size $image_size \
  --learning_rate 0.001
done