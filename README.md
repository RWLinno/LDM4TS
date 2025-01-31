# LDM4TS: Vision-Enhanced Time Series Forecasting via Latent Diffusion Models

### Environment
We implement the experiments on a Linux Server with CUDA 12.2 equipped with 4x A6000 GPUs.
Install Python>=3.8 with Pytorch>=1.4.4. For convenience, execute the following command.
```
conda create -n LDM4TS python==3.9
conda activate LDM4TS
pip install -r requirements.txt
```

### Dataset 
You can obtain the well pre-processed datasets from [[Google Drive]](https://drive.google.com/drive/folders/13Cg1KYOlzM5C7K8gK8NfC-F3EYxkM3D2?usp=sharing) or [[Baidu Drive]](https://pan.baidu.com/s/1r3KhGd0Q9PJIUZdfEYoymg?pwd=i9iy), Then place the downloaded data in the folder`./dataset`. 

### Structure
```
LDM4TS/
│───README.md
│───requirements.txt
│───run.py
│───run_few.py
│───run_ldm.py
│───run_zero.py
│───dataset/
│   │───ETT/
│   │───Weather/
│   │───Electricity/
│   │───Traffic/
│   └───...
│───scripts/
│   │───long_term_forecast/
│   │───short_term_forecast/
│   │───few_shot/
│   │───zero_shot/
│   │───ablation/
│   └───...
│───src/
│   │───LDM4TS/model.py
│   │───LDM4TS/tools.py
│   │───...
│───utils/...
│───models/...
│───layers/...
│───exp/...
│───tutorial/...
│───logs/...
│───image_visualization/...
└───...
```

### Quick Start

```
# 1. Long-term forecasting on ETTh1 dataset
python run_ldm.py --task_name long_term_forecast \
    --is_training 1 \
    --model LDM4TS \
    --data ETTh1 \
    --features M \
    --seq_len 96 \
    --label_len 48 \
    --pred_len 96 \
    --d_model 256 \
    --d_fusion 256 \
    --learning_rate 0.001 \
    --batch_size 32 \
    --model_id ETTh1_test

# 2. Test only (checkpoint is required)
python run_ldm.py --task_name long_term_forecast \
    --is_training 0 \
    --model LDM4TS \
    --data ETTh1 \
    --features M \
    --seq_len 96 \
    --label_len 48 \
    --pred_len 96 \
    --d_model 256 \
    --d_fusion 256 \
    --model_id ETTh1_test

# 3. Run baseline models with run.py (following Time-Series-Library conventions)
python run.py --task_name long_term_forecast \
    --is_training 1 \
    --model Autoformer \
    --data ETTh1 \
    --features M \
    --seq_len 96 \
    --label_len 48 \
    --pred_len 96 \
    --d_model 512 \
    --learning_rate 0.0001 \
    --batch_size 32 \
    --model_id autoformer_test

# 4. or we can run the script
bash ./scripts/test.sh
nohup bash ./scripts/test.sh > ./logs/test.txt 2>&1 &
```
Key Arguments Explanation
- `task_name`: Type of forecasting task [long_term_forecast, few_shot_forecast, zero_shot_forecast, etc.]
- `is_training`: 1 for training, 0 for testing only
- `model`: Model name [LDM4TS, Transformer, Autoformer, etc.]
- `data`: Dataset name [ETTh1, ETTh2, Weather, etc.]
- `features`: Forecasting task type [M: multivariate, S: univariate]
- `seq_len`: Input sequence length
- `pred_len`: Prediction sequence length
- `d_model`: Model dimension
- `d_fusion`: Fusion dimension (LDM4TS only)
- `learning_rate`: Learning rate
- `batch_size`: Batch size
- `model_id`: Model ID for saving and logging

### Forecasting
```
# Long-term Forecasting
bash ./scripts/long_term_forecast/ETT_script/LDM4TS_ETTm2.sh
nohup bash ./scripts/long_term_forecast/Weather_script/LDM4TS.sh > ./logs/LDM4TS_weather.txt 2>&1 &

# Short-term Forecasting 
# Note: this task is still being optimized and may not currently perform as well as a dedicated short-term prediction model
nohup bash ./scripts/short_term_forecast/LDM4TS_M4.sh > ./logs/LDM4TS_M4.txt 2>&1 &
...

# Few-shot Forecasting
bash ./scripts/few_shot/LDM4TS_ETTh1_few_shot.sh
nohup bash ./scripts/few_shot_forecast/Traffic_script/DLinear.sh > ./logs/DLinear_Traffic_few.txt 2>&1 &

# if you want to run the few-shot forecasting with 5% of the data
bash ./scripts/few_shot_forecast/LDM4TS_ETTh1_few_shot_5p.sh

# Zero-shot Forecasting
bash ./scripts/zero_shot_forecast/LDM4TS_ETTh1_zero_shot.sh
nohup bash ./scripts/zero_shot_forecast/ETT_script/Reformer_ETTh1_ETTh2.sh > ./logs/Reformer_ETTh1_ETTh2.sh 2>&1 &
```

### Ablation
```
# Component analysis
nohup bash ./scripts/ablation/LDM4TS_weather_without_ldm.sh > ./logs/LDM4TS_weather_without_ldm.txt 2>&1 &
nohup bash ./scripts/ablation/LDM4TS_weather_without_TE.sh > ./logs/LDM4TS_weather_without_TE.txt 2>&1 &
nohup bash ./scripts/ablation/LDM4TS_weather_without_VE.sh > ./logs/LDM4TS_weather_without_VE.txt 2>&1 &
nohup bash ./scripts/ablation/LDM4TS_weather_without_SEG.sh > ./logs/LDM4TS_weather_without_SEG.txt 2>&1 &
nohup bash ./scripts/ablation/LDM4TS_weather_without_GAF.sh > ./logs/LDM4TS_weather_without_GAF.txt 2>&1 &
nohup bash ./scripts/ablation/LDM4TS_weather_without_RP.sh > ./logs/LDM4TS_weather_without_RP.txt 2>&1 &

# Hyper-parameter tuning
nohup bash ./scripts/ablation/LDM4TS_ETTh1_seqlen.sh > ./logs/LDM4TS_ETTh1_seqlen.txt 2>&1 &
nohup bash ./scripts/ablation/LDM4TS_ETTh1_dmodel.sh > ./logs/LDM4TS_ETTh1_dmodel.txt 2>&1 &
nohup bash ./scripts/ablation/LDM4TS_ETTh1_dfusion.sh > ./logs/LDM4TS_ETTh1_dfusion.txt 2>&1 &
```

### Tutorial
1. Visualization of the Reconstructed Images
We provide a Jupyter notebook `./tutorial/Vis_Images.ipynb` to visualize the reconstructed multi-view vision representations. You can find the reconstructed images in the folder `./image_visualization/` after running the LDM4TS model if turning on the `save_images` option in the config file.

2. Visualization of the Forecasting Results
We provide a Jupyter notebook `./tutorial/Vis_Forecasting.ipynb` to visualize the forecasting results. The notebook will load prediction and ground truth data from `./vis_forecasting/{dataset}/` folder.

3. Visualization of Hyper-parameter Tuning
We provide a Jupyter notebook `./tutorial/Vis_Hyperparameter.ipynb` to visualize the hyper-parameter tuning results. The notebook will load the results from the `./exp/ablation/` folder to draw the curves.
...

## Future work
After the paper review, we plan to organize and optimize the code to improve its usability and maintainability. 
Meanwhile, we will refine the experimental results to cover more datasets and application scenarios to further validate the broad applicability of the model. 
In addition, we intend to establish a systematic **benchmarking** platform focused on diffusion-based models, integrating datasets and evaluation metrics for various time series tasks, aiming to promote community research and progress in this area.

## Citation
If you find this repo useful, please cite our paper. 
That's very important for us. Thank you!
```
xxx
```

## Acknowledgement
xxx
