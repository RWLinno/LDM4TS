export CUDA_VISIBLE_DEVICES=7
# exchange_rate
nohup bash ./scripts/long_term_forecast/Exchange_script/LDM4TS.sh > ./logs/LDM4TS_Exchange.txt 2>&1 &
nohup bash ./scripts/long_term_forecast/Exchange_script/TimeLLM.sh > ./logs/TimeLLM_Exchange.txt 2>&1 &
nohup bash ./scripts/long_term_forecast/Exchange_script/TimeMixer++.sh > ./logs/TimeMixer++_Exchange.txt 2>&1 &
nohup bash ./scripts/long_term_forecast/Exchange_script/WPMixer.sh > ./logs/WPMixer_Exchange.txt 2>&1 &
nohup bash ./scripts/long_term_forecast/Exchange_script/VisionTS.sh > ./logs/VisionTS_Exchange.txt 2>&1 &

# main results
nohup bash ./scripts/LDM4TS_512/LDM4TS_ETTh1_512.sh > ./logs/LDM4TS_ETTh1_512.txt 2>&1 &
nohup bash ./scripts/LDM4TS_512/LDM4TS_ETTh2_512.sh > ./logs/LDM4TS_ETTh2_512.txt 2>&1 &
nohup bash ./scripts/LDM4TS_512/LDM4TS_ETTm1_512.sh > ./logs/LDM4TS_ETTm1_512.txt 2>&1 &
nohup bash ./scripts/LDM4TS_512/LDM4TS_ETTm2_512.sh > ./logs/LDM4TS_ETTm2_512.txt 2>&1 &
nohup bash ./scripts/LDM4TS_512/LDM4TS_ECL_512.sh > ./logs/LDM4TS_ECL_512.txt 2>&1 &
nohup bash ./scripts/LDM4TS_512/LDM4TS_Traffic_512.sh > ./logs/LDM4TS_Traffic_512.txt 2>&1 &
nohup bash ./scripts/LDM4TS_512/LDM4TS_Weather_512.sh > ./logs/LDM4TS_Weather_512.txt 2>&1 &
nohup bash ./scripts/LDM4TS_512/LDM4TS_Exchange_512.sh > ./logs/LDM4TS_Exchange_512.txt 2>&1 &

nohup bash ./scripts/LDM4TS_96/LDM4TS_ETTh1.sh > ./logs/LDM4TS_ETTh1_96.txt 2>&1 &
nohup bash ./scripts/LDM4TS_96/LDM4TS_ETTh2.sh > ./logs/LDM4TS_ETTh2_96.txt 2>&1 &
nohup bash ./scripts/LDM4TS_96/LDM4TS_ETTm1.sh > ./logs/LDM4TS_ETTm1_96.txt 2>&1 &
nohup bash ./scripts/LDM4TS_96/LDM4TS_ETTm2.sh > ./logs/LDM4TS_ETTm2_96.txt 2>&1 &
nohup bash ./scripts/LDM4TS_96/LDM4TS_ECL.sh > ./logs/LDM4TS_ECL_96.txt 2>&1 &
nohup bash ./scripts/LDM4TS_96/LDM4TS_Traffic.sh > ./logs/LDM4TS_Traffic_96.txt 2>&1 &

nohup bash ./scripts/LDM4TS_96/LDM4TS_Weather.sh > ./logs/LDM4TS_Weather_96.txt 2>&1 &
nohup bash ./scripts/LDM4TS_96/LDM4TS_Exchange.sh > ./logs/LDM4TS_Exchange_96.txt 2>&1 &

# few-shot 10
nohup bash ./scripts/few_shot_forecast_10p/ECL_script/LDM4TS.sh > ./logs/LDM4TS_96_ECL_10p.txt 2>&1 &

nohup bash ./scripts/few_shot_forecast_10p/ETT_script/LDM4TS_ETTh2.sh > ./logs/LDM4TS_ETTh2_10p.txt 2>&1 &
nohup bash ./scripts/few_shot_forecast_10p/ETT_script/LDM4TS_ETTm2.sh > ./logs/LDM4TS_ETTm2_10p.txt 2>&1 &
nohup bash ./scripts/few_shot_forecast_10p/ETT_script/LDM4TS_ETTh1.sh > ./logs/LDM4TS_ETTh1_10p.txt 2>&1 &
nohup bash ./scripts/few_shot_forecast_10p/ETT_script/LDM4TS_ETTm1.sh > ./logs/LDM4TS_ETTm1_10p.txt 2>&1 &
nohup bash ./scripts/few_shot_forecast_10p/Traffic_script/LDM4TS_Traffic.sh > ./logs/LDM4TS_Traffic_10p.txt 2>&1 &
nohup bash ./scripts/few_shot_forecast_10p/Weather_script/LDM4TS_Weather.sh > ./logs/LDM4TS_Weather_10p.txt 2>&1 &
nohup bash ./scripts/few_shot_forecast_10p/Exchange_script/LDM4TS_Exchange.sh > ./logs/LDM4TS_Exchange_10p.txt 2>&1 &

# few-shot 5
nohup bash ./scripts/few_shot_forecast_5p/ECL_script/LDM4TS.sh > ./logs/LDM4TS_96_ECL_5p.txt 2>&1 &

nohup bash ./scripts/few_shot_forecast_5p/ETT_script/LDM4TS_ETTh2.sh > ./logs/LDM4TS_ETTh2_5p.txt 2>&1 &
nohup bash ./scripts/few_shot_forecast_5p/ETT_script/LDM4TS_ETTh1.sh > ./logs/LDM4TS_ETTh1_5p.txt 2>&1 &
nohup bash ./scripts/few_shot_forecast_5p/ETT_script/LDM4TS_ETTm1.sh > ./logs/LDM4TS_ETTm1_5p.txt 2>&1 &
nohup bash ./scripts/few_shot_forecast_5p/ETT_script/LDM4TS_ETTm2.sh > ./logs/LDM4TS_ETTm2_5p.txt 2>&1 &
nohup bash ./scripts/few_shot_forecast_5p/Traffic_script/LDM4TS_Traffic.sh > ./logs/LDM4TS_Traffic_5p.txt 2>&1 &
nohup bash ./scripts/few_shot_forecast_5p/Weather_script/LDM4TS_Weather.sh > ./logs/LDM4TS_Weather_5p.txt 2>&1 &
nohup bash ./scripts/few_shot_forecast_5p/Exchange_script/LDM4TS_Exchange.sh > ./logs/LDM4TS_Exchange_5p.txt 2>&1 &

# zero-shot
nohup bash ./scripts/zero_shot_forecast/ETT_script/LDM4TS_ETTh2_ETTh1.sh > ./logs/LDM4TS_ETTh2_ETTh1_zero_shot.txt 2>&1 &
nohup bash ./scripts/zero_shot_forecast/ETT_script/LDM4TS_ETTm1_ETTh2.sh > ./logs/LDM4TS_ETTm1_ETTh2_zero_shot.txt 2>&1 &
nohup bash ./scripts/zero_shot_forecast/ETT_script/LDM4TS_ETTm2_ETTh2.sh > ./logs/LDM4TS_ETTm2_ETTh2_zero_shot.txt 2>&1 &


# 跑iTransformer的few-shot实验
export CUDA_VISIBLE_DEVICES=7
nohup bash ./scripts/few_shot_forecast_10p/ECL_script/iTransformer.sh > ./logs/iTransformer_ECL_10p.txt 2>&1 &

