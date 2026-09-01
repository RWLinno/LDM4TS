
export CUDA_VISIBLE_DEVICES=2
model_name=LDM4TS
seq_len=512
d_fusion=256
d_model=256
d_ldm=256
image_size=64
unet_layers=1

learning_rate=0.001
batch_size=32
num_workers=32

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
  --seq_len $seq_len \
  --label_len 48 \
  --pred_len $pred_len \
  --factor 3 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --e_layers 1 \
  --des 'Exp' \
  --periodicity 24 \
  --d_fusion $d_fusion \
  --d_model $d_model \
  --d_ldm $d_ldm \
  --image_size $image_size \
  --unet_layers $unet_layers \
  --batch_size $batch_size \
  --num_workers $num_workers \
  --learning_rate $learning_rate \
  --itr 1

done