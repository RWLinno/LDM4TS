#!/bin/bash

# Run LDM4TS probabilistic forecasting for all datasets
nohup bash ./scripts/probabilistic_forecast/ETTh1.sh diffusion 192 > LDM4TS_Prob_ETTh1_192.txt 2>&1 &

nohup bash ./scripts/probabilistic_forecast/ETTh2.sh diffusion 192 > LDM4TS_Prob_ETTh2_192.txt 2>&1 &

nohup bash ./scripts/probabilistic_forecast/ETTm1.sh diffusion 192 > LDM4TS_Prob_ETTm1_192.txt 2>&1 &

nohup bash ./scripts/probabilistic_forecast/ETTm2.sh diffusion 192 > LDM4TS_Prob_ETTm2_192.txt 2>&1 &

nohup bash ./scripts/probabilistic_forecast/electricity.sh diffusion 192 > LDM4TS_Prob_ECL_192.txt 2>&1 &

nohup bash ./scripts/probabilistic_forecast/traffic.sh diffusion 192 > LDM4TS_Prob_Traffic_192.txt 2>&1 &

echo "All probabilistic forecasting jobs submitted!" 