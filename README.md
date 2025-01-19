# LDM4TS: Vision-Based Time Series Forecasting via Latent Diffusion Model

## Setup

### Environment
For convenience, execute the following command.
```
conda create -n LDM4TS python=3.8
conda activate LDM4TS
pip install -r requirements.txt
```

### Dataset 
You can obtain the well pre-processed datasets from [[Google Drive]](https://drive.google.com/drive/folders/13Cg1KYOlzM5C7K8gK8NfC-F3EYxkM3D2?usp=sharing) or [[Baidu Drive]](https://pan.baidu.com/s/1r3KhGd0Q9PJIUZdfEYoymg?pwd=i9iy), Then place the downloaded data in the folder`./dataset`. Here is a summary of supported datasets.

## Usage

### Structure

### Baselines

### Long-term Forecasting
```
bash ./scripts/long_term_forecast/ETT_script/LDM4TS_ETTh1.sh

nohup bash ./scripts/long_term_forecast/Weather_script/LDM4TS.sh > ./logs/LDM4TS_weather.txt 2>&1 &

```

### Short-term Forecasting
```
nohup bash ./scripts/short_term_forecast/LDM4TS_M4.sh > ./logs/LDM4TS_M4.txt 2>&1 &
```

### Few-shot Forecasting
```
bash ./scripts/few_shot/LDM4TS_ETTh1_few_shot.sh

nohup bash ./scripts/few_shot/Traffic_script/DLinear.sh > ./logs/DLinear_Traffic_few.txt 2>&1 &

### Zero-shot Forecasting
```
bash ./scripts/zero_shot/LDM4TS_ETTh1_zero_shot.sh


nohup bash ./scripts/zero_shot_forecast/ETT_script/Reformer_ETTh1_ETTh2.sh > ./logs/Reformer_ETTh1_ETTh2.sh 2>&1 &
```

### Ablation
```
# Component analysis
nohup bash ./scripts/ablation/LDM4TS_weather_without_ldm.sh > ./logs/LDM4TS_weather_without_ldm.txt 2>&1 &
nohup bash ./scripts/ablation/LDM4TS_weather_without_TE.sh > ./logs/LDM4TS_weather_without_TE.txt 2>&1 &
nohup bash ./scripts/ablation/LDM4TS_weather_without_VE.sh > ./logs/LDM4TS_weather_without_VE.txt 2>&1 &


# Hyper-parameter tuning
nohup bash ./scripts/ablation/LDM4TS_ETTh1_seqlen.sh > ./logs/LDM4TS_ETTh1_seqlen.txt 2>&1 &
nohup bash ./scripts/ablation/LDM4TS_ETTh1_dmodel.sh > ./logs/LDM4TS_ETTh1_dmodel.txt 2>&1 &
nohup bash ./scripts/ablation/LDM4TS_ETTh1_dfusion.sh > ./logs/LDM4TS_ETTh1_dfusion.txt 2>&1 &
```

### Tutorial
1. Visualization of the Reconstructed Images
you can find the reconstructed images in the folder `./image_visualization/` after
running the LDM4TS model if turning on the `save_images` option in the config file.


2. Visualization of the Forecasting results


## Citation
If you find this repo useful, please cite our paper. 
That's very important for us. Thank you!

```

```

## Contact

## Acknowledgement

