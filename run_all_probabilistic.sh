#!/bin/bash

# Run probabilistic forecasting for all datasets
# Following the experimental settings from the paper

# Set common parameters
MODEL=LDM4TS
SEQ_LEN=168
LABEL_LEN=48
BATCH_SIZE=32
LEARNING_RATE=0.001
TRAIN_EPOCHS=10
NUM_SAMPLES=100
NUM_TIMESTEPS=20
BETA_START=0.0001
BETA_END=0.02
D_MODEL=256
D_FUSION=256
E_LAYERS=2
D_LAYERS=1
UNCERTAINTY_METHOD="diffusion"  # Options: diffusion, dropout, ensemble

# Define datasets configuration
declare -A DATASETS
DATASETS=(
  ["ETTh1"]="./dataset/ETT-small/;ETTh1.csv;7"
  ["ETTh2"]="./dataset/ETT-small/;ETTh2.csv;7"
  ["ETTm1"]="./dataset/ETT-small/;ETTm1.csv;7"
  ["ETTm2"]="./dataset/ETT-small/;ETTm2.csv;7"
  ["electricity"]="./dataset/;ECL.csv;321"
  ["traffic"]="./dataset/;traffic.csv;862"
)

# Prediction lengths
PRED_LENS=(96 192 336 720)

# Seeds
SEEDS=(1 2 3)

# Run experiments for each dataset, prediction length, and seed
for DATASET_NAME in "${!DATASETS[@]}"; do
  # Parse dataset information
  IFS=';' read -r ROOT_PATH DATA_PATH ENC_IN <<< "${DATASETS[$DATASET_NAME]}"
  
  for PRED_LEN in "${PRED_LENS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
      EXPERIMENT_NAME="${DATASET_NAME}_${PRED_LEN}_${UNCERTAINTY_METHOD}_seed${SEED}"
      LOG_FILE="logs/probabilistic_${EXPERIMENT_NAME}.log"
      
      echo "Running experiment: ${EXPERIMENT_NAME}"
      
      # Ensure log directory exists
      mkdir -p logs
      
      # Run training
      echo "Training for ${EXPERIMENT_NAME}..."
      python run_ldm.py \
        --task_name probabilistic_forecast \
        --is_training 1 \
        --model_id "prob_${EXPERIMENT_NAME}" \
        --model $MODEL \
        --data $DATASET_NAME \
        --root_path $ROOT_PATH \
        --data_path $DATA_PATH \
        --features M \
        --seq_len $SEQ_LEN \
        --label_len $LABEL_LEN \
        --pred_len $PRED_LEN \
        --enc_in $ENC_IN \
        --dec_in $ENC_IN \
        --c_out $ENC_IN \
        --d_model $D_MODEL \
        --d_fusion $D_FUSION \
        --e_layers $E_LAYERS \
        --d_layers $D_LAYERS \
        --batch_size $BATCH_SIZE \
        --learning_rate $LEARNING_RATE \
        --train_epochs $TRAIN_EPOCHS \
        --uncertainty_method $UNCERTAINTY_METHOD \
        --num_samples $NUM_SAMPLES \
        --num_timesteps $NUM_TIMESTEPS \
        --beta_start $BETA_START \
        --beta_end $BETA_END \
        --seed $SEED \
        --inverse > $LOG_FILE 2>&1
      
      # Run testing
      echo "Testing for ${EXPERIMENT_NAME}..."
      python run_ldm.py \
        --task_name probabilistic_forecast \
        --is_training 0 \
        --model_id "prob_${EXPERIMENT_NAME}" \
        --model $MODEL \
        --data $DATASET_NAME \
        --root_path $ROOT_PATH \
        --data_path $DATA_PATH \
        --features M \
        --seq_len $SEQ_LEN \
        --label_len $LABEL_LEN \
        --pred_len $PRED_LEN \
        --enc_in $ENC_IN \
        --dec_in $ENC_IN \
        --c_out $ENC_IN \
        --d_model $D_MODEL \
        --d_fusion $D_FUSION \
        --uncertainty_method $UNCERTAINTY_METHOD \
        --num_samples $NUM_SAMPLES \
        --num_timesteps $NUM_TIMESTEPS \
        --beta_start $BETA_START \
        --beta_end $BETA_END \
        --seed $SEED \
        --inverse >> $LOG_FILE 2>&1
      
      echo "Completed ${EXPERIMENT_NAME}"
    done
  done
done

echo "All probabilistic forecasting experiments completed!"

# Run evaluation to summarize results
python scripts/summarize_probabilistic_results.py --results_dir ./results/prob_metrics/ 