#!/bin/bash

mkdir -p ./prob_results

nohup python run_prob.py --dataset 'ETTh1' --pred_len 192 --gpu 1 --batch_size 64 --epochs 10 > ./prob_ETTh1_192.txt 2>&1 &