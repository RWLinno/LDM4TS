export CUDA_VISIBLE_DEVICES=6
model_name=LDM4TS
seq_len=96
d_model=64
d_fusion=64
unet_layers=3
image_size=96
use_ddim=True
d_ff=32
d_ldm=128

for pred_len in 96 192 336 720; do

python -u run_ldm.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/traffic/ \
  --data_path traffic.csv \
  --model_id Traffic_${seq_len}_${pred_len} \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len ${seq_len} \
  --label_len 48 \
  --pred_len ${pred_len} \
  --batch_size 8 \
  --e_layers 2 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 862 \
  --dec_in 862 \
  --c_out 862 \
  --des 'Exp' \
  --learning_rate 0.0002 \
  --d_model ${d_model} \
  --d_fusion ${d_fusion} \
  --unet_layers ${unet_layers} \
  --image_size ${image_size} \
  --use_ddim ${use_ddim} \
  --d_ff ${d_ff} \
  --d_ldm ${d_ldm} \
  --itr 1
done