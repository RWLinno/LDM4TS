export CUDA_VISIBLE_DEVICES=7
model_name=LDM4TS
seq_len=512
d_model=64
d_ff=32
d_ldm=64
d_fusion=256
unet_layers=2
image_size=128
dropout=0.15

for pred_len in 96 192 336 720
do

python -u run_ldm.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh1.csv \
  --model_id ETTh1_$seq_len'_'$pred_len \
  --model $model_name \
  --data ETTh1 \
  --features M \
  --seq_len 512 \
  --label_len 48 \
  --pred_len $pred_len \
  --e_layers 2 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des 'Exp' \
  --periodicity 24 \
  --learning_rate 0.0008 \
  --align_const 0.1 \
  --itr 1 \
  --d_model $d_model \
  --d_ff $d_ff \
  --d_ldm $d_ldm \
  --d_fusion $d_fusion \
  --unet_layers $unet_layers \
  --image_size $image_size \
  --dropout $dropout

done