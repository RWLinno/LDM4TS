export CUDA_VISIBLE_DEVICES=4

model_name=LDM4TS
seq_len=96
batch_size=4
d_model=64
d_ff=64

for pred_len in 96 192 336 720
do

python -u run_ldm.py \
  --task_name few_shot_forecast \
  --percent 0.05 \
  --is_training 1 \
  --root_path ./dataset/electricity/ \
  --data_path electricity.csv \
  --model_id ECL_${pred_len}_${pred_len} \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len ${seq_len} \
  --label_len 48 \
  --batch_size ${batch_size} \
  --d_model ${d_model} \
  --d_ff ${d_ff} \
  --pred_len ${pred_len} \
  --e_layers 2 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 321 \
  --dec_in 321 \
  --c_out 321 \
  --des 'Exp' \
  --learning_rate 0.0008 \
  --itr 1

done
