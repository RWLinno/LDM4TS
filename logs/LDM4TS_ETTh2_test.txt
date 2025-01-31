nohup: ignoring input
True
Args in experiment:
[1mBasic Config[0m
  Task Name:          long_term_forecast  Is Training:        1                   
  Model ID:           ETTh2_512_96        Model:              LDM4TS              

[1mData Loader[0m
  Data:               ETTh2               Root Path:          ./dataset/ETT-small/
  Data Path:          ETTh2.csv           Features:           M                   
  Target:             OT                  Freq:               h                   
  Checkpoints:        ./checkpoints/      

[1mForecasting Task[0m
  Seq Len:            512                 Label Len:          48                  
  Pred Len:           96                  Seasonal Patterns:  Monthly             
  Inverse:            0                   

[1mModel Parameters[0m
  Top k:              5                   Num Kernels:        6                   
  Enc In:             7                   Dec In:             7                   
  C Out:              7                   d model:            128                 
  n heads:            8                   e layers:           2                   
  d layers:           1                   d FF:               768                 
  Moving Avg:         25                  Factor:             1                   
  Distil:             1                   Dropout:            0.1                 
  Embed:              timeF               Activation:         gelu                

[1mRun Parameters[0m
  Num Workers:        12                  Itr:                3                   
  Train Epochs:       10                  Batch Size:         16                  
  Patience:           3                   Learning Rate:      0.001               
  Des:                Exp                 Loss:               MSE                 
  Lradj:              type1               Use Amp:            0                   

[1mGPU[0m
  Use GPU:            1                   GPU:                0                   
  Use Multi GPU:      0                   Devices:            0,1,2,3             

[1mDe-stationary Projector Params[0m
  P Hidden Dims:      128, 128            P Hidden Layers:    2                   

Use GPU: cuda:0
dataset description: The Electricity Transformer Temperature (ETT) is a crucial indicator in the electric power long-term deployment. This dataset consists of 2 years data from two separated counties in China. To explore the granularity on the Long sequence time-series forecasting (LSTF) problem, different subsets are created, {ETTh1, ETTh2} for 1-hour-level and ETTm1 for 15-minutes-level. Each data point consists of the target value ”oil temperature” and 6 power load features. The train/val/test is 12/4/4 months.


Learnable model parameters: 5,718,661
Total model parameters: 308,337,004
>>>>>>>start training : long_term_forecast_ETTh2_512_96_LDM4TS_ETTh2_ftM_sl512_ll48_pl96_dm128_fs1_0>>>>>>>>>>>>>>>>>>>>>>>>>>
train 8033
val 2785
test 2785
	iters: 100, epoch: 1 | loss: 0.1958717
	speed: 1.3417s/iter; left time: 6616.1037s
	iters: 200, epoch: 1 | loss: 0.4054740
	speed: 1.2965s/iter; left time: 6263.1735s
	iters: 300, epoch: 1 | loss: 0.2814821
	speed: 1.2984s/iter; left time: 6142.6496s
	iters: 400, epoch: 1 | loss: 0.4861076
	speed: 1.2931s/iter; left time: 5988.2283s
	iters: 500, epoch: 1 | loss: 0.4092750
	speed: 1.2985s/iter; left time: 5883.6109s
Epoch: 1 cost time: 655.7851479053497
Epoch: 1, Steps: 503 | Train Loss: 0.4342540 Vali Loss: 0.2649589 Test Loss: 0.3235022
Validation loss decreased (inf --> 0.264959).  Saving model ...
The current model save path is: ./checkpoints/long_term_forecast_ETTh2_512_96_LDM4TS_ETTh2_ftM_sl512_ll48_pl96_dm128_fs1_0/checkpoint.pth
Updating learning rate to 0.001
	iters: 100, epoch: 2 | loss: 0.3171272
	speed: 5.9134s/iter; left time: 26184.6461s
	iters: 200, epoch: 2 | loss: 0.3113929
	speed: 1.2970s/iter; left time: 5613.3791s
	iters: 300, epoch: 2 | loss: 0.2185249
	speed: 1.3020s/iter; left time: 5504.7969s
	iters: 400, epoch: 2 | loss: 0.2490960
	speed: 1.3043s/iter; left time: 5384.3240s
	iters: 500, epoch: 2 | loss: 0.2339741
	speed: 1.2995s/iter; left time: 5234.2168s
Epoch: 2 cost time: 652.7350058555603
Epoch: 2, Steps: 503 | Train Loss: 0.3373446 Vali Loss: 0.3024609 Test Loss: 0.3784246
EarlyStopping counter: 1 out of 3
Updating learning rate to 0.0005
	iters: 100, epoch: 3 | loss: 0.1654044
	speed: 5.9426s/iter; left time: 23324.7044s
	iters: 200, epoch: 3 | loss: 0.1833043
	speed: 1.3069s/iter; left time: 4998.8937s
	iters: 300, epoch: 3 | loss: 0.2474766
	speed: 1.2938s/iter; left time: 4819.4309s
	iters: 400, epoch: 3 | loss: 0.4594640
	speed: 1.2952s/iter; left time: 4695.1057s
	iters: 500, epoch: 3 | loss: 0.1897121
	speed: 1.2962s/iter; left time: 4568.9458s
Epoch: 3 cost time: 652.7872822284698
Epoch: 3, Steps: 503 | Train Loss: 0.2653963 Vali Loss: 0.2750362 Test Loss: 0.3819304
EarlyStopping counter: 2 out of 3
Updating learning rate to 0.00025
	iters: 100, epoch: 4 | loss: 0.2445134
	speed: 5.9271s/iter; left time: 20282.3751s
	iters: 200, epoch: 4 | loss: 0.2026304
	speed: 1.2853s/iter; left time: 4269.9063s
	iters: 300, epoch: 4 | loss: 0.1751607
	speed: 1.2888s/iter; left time: 4152.5570s
	iters: 400, epoch: 4 | loss: 0.2553947
	speed: 1.2956s/iter; left time: 4044.8058s
	iters: 500, epoch: 4 | loss: 0.2649094
	speed: 1.2874s/iter; left time: 3890.5284s
Epoch: 4 cost time: 648.2965753078461
Epoch: 4, Steps: 503 | Train Loss: 0.2321946 Vali Loss: 0.2840506 Test Loss: 0.3593597
EarlyStopping counter: 3 out of 3
Early stopping
>>>>>>>testing : long_term_forecast_ETTh2_512_96_LDM4TS_ETTh2_ftM_sl512_ll48_pl96_dm128_fs1_0<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
test 2785
test shape: (2785, 96, 7) (2785, 96, 7)
test shape: (2785, 96, 7) (2785, 96, 7)
mse:0.32404622435569763, mae:0.37789416313171387, dtw:-999
Use GPU: cuda:0
dataset description: The Electricity Transformer Temperature (ETT) is a crucial indicator in the electric power long-term deployment. This dataset consists of 2 years data from two separated counties in China. To explore the granularity on the Long sequence time-series forecasting (LSTF) problem, different subsets are created, {ETTh1, ETTh2} for 1-hour-level and ETTm1 for 15-minutes-level. Each data point consists of the target value ”oil temperature” and 6 power load features. The train/val/test is 12/4/4 months.


Learnable model parameters: 5,718,661
Total model parameters: 308,337,004
>>>>>>>start training : long_term_forecast_ETTh2_512_96_LDM4TS_ETTh2_ftM_sl512_ll48_pl96_dm128_fs1_1>>>>>>>>>>>>>>>>>>>>>>>>>>
train 8033
val 2785
test 2785
	iters: 100, epoch: 1 | loss: 0.3450186
	speed: 1.3023s/iter; left time: 6421.6611s
	iters: 200, epoch: 1 | loss: 0.2464148
	speed: 1.3032s/iter; left time: 6295.8844s
	iters: 300, epoch: 1 | loss: 0.2926967
	speed: 1.2995s/iter; left time: 6147.7253s
	iters: 400, epoch: 1 | loss: 0.6747618
	speed: 1.2905s/iter; left time: 5976.3342s
	iters: 500, epoch: 1 | loss: 0.2485677
	speed: 1.2889s/iter; left time: 5840.1551s
Epoch: 1 cost time: 651.2460744380951
Epoch: 1, Steps: 503 | Train Loss: 0.4289431 Vali Loss: 0.2567292 Test Loss: 0.3160105
Validation loss decreased (inf --> 0.256729).  Saving model ...
The current model save path is: ./checkpoints/long_term_forecast_ETTh2_512_96_LDM4TS_ETTh2_ftM_sl512_ll48_pl96_dm128_fs1_1/checkpoint.pth
Updating learning rate to 0.001
	iters: 100, epoch: 2 | loss: 0.3260247
	speed: 5.9412s/iter; left time: 26307.6118s
	iters: 200, epoch: 2 | loss: 0.3371701
	speed: 1.3232s/iter; left time: 5726.7486s
	iters: 300, epoch: 2 | loss: 0.2527975
	speed: 1.3169s/iter; left time: 5567.7765s
	iters: 400, epoch: 2 | loss: 0.3869677
	speed: 1.3119s/iter; left time: 5415.6955s
	iters: 500, epoch: 2 | loss: 0.2361687
	speed: 1.3147s/iter; left time: 5295.6319s
Epoch: 2 cost time: 661.7113382816315
Epoch: 2, Steps: 503 | Train Loss: 0.3533029 Vali Loss: 0.2941264 Test Loss: 0.3609498
EarlyStopping counter: 1 out of 3
Updating learning rate to 0.0005
	iters: 100, epoch: 3 | loss: 0.2219796
	speed: 5.8887s/iter; left time: 23113.1167s
	iters: 200, epoch: 3 | loss: 0.2216360
	speed: 1.2447s/iter; left time: 4760.8101s
	iters: 300, epoch: 3 | loss: 0.2866688
	speed: 1.2444s/iter; left time: 4635.2701s
	iters: 400, epoch: 3 | loss: 0.2035563
	speed: 1.2476s/iter; left time: 4522.6137s
	iters: 500, epoch: 3 | loss: 0.2421003
	speed: 1.2424s/iter; left time: 4379.4733s
Epoch: 3 cost time: 627.9038941860199
Epoch: 3, Steps: 503 | Train Loss: 0.2804255 Vali Loss: 0.2975990 Test Loss: 0.3788999
EarlyStopping counter: 2 out of 3
Updating learning rate to 0.00025
	iters: 100, epoch: 4 | loss: 0.1678679
	speed: 5.7003s/iter; left time: 19506.3402s
	iters: 200, epoch: 4 | loss: 0.1564816
	speed: 1.2378s/iter; left time: 4112.0240s
	iters: 300, epoch: 4 | loss: 0.4318334
	speed: 1.2390s/iter; left time: 3992.0566s
	iters: 400, epoch: 4 | loss: 0.2805665
	speed: 1.2391s/iter; left time: 3868.4821s
	iters: 500, epoch: 4 | loss: 0.1932004
	speed: 1.2399s/iter; left time: 3746.9781s
Epoch: 4 cost time: 622.9343793392181
Epoch: 4, Steps: 503 | Train Loss: 0.2472999 Vali Loss: 0.2812037 Test Loss: 0.4060472
EarlyStopping counter: 3 out of 3
Early stopping
>>>>>>>testing : long_term_forecast_ETTh2_512_96_LDM4TS_ETTh2_ftM_sl512_ll48_pl96_dm128_fs1_1<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
test 2785
test shape: (2785, 96, 7) (2785, 96, 7)
test shape: (2785, 96, 7) (2785, 96, 7)
mse:0.31646597385406494, mae:0.3746010363101959, dtw:-999
Use GPU: cuda:0
dataset description: The Electricity Transformer Temperature (ETT) is a crucial indicator in the electric power long-term deployment. This dataset consists of 2 years data from two separated counties in China. To explore the granularity on the Long sequence time-series forecasting (LSTF) problem, different subsets are created, {ETTh1, ETTh2} for 1-hour-level and ETTm1 for 15-minutes-level. Each data point consists of the target value ”oil temperature” and 6 power load features. The train/val/test is 12/4/4 months.


Learnable model parameters: 5,718,661
Total model parameters: 308,337,004
>>>>>>>start training : long_term_forecast_ETTh2_512_96_LDM4TS_ETTh2_ftM_sl512_ll48_pl96_dm128_fs1_2>>>>>>>>>>>>>>>>>>>>>>>>>>
train 8033
val 2785
test 2785
	iters: 100, epoch: 1 | loss: 0.4894683
	speed: 1.2577s/iter; left time: 6201.8843s
	iters: 200, epoch: 1 | loss: 0.5003667
	speed: 1.2762s/iter; left time: 6165.4747s
	iters: 300, epoch: 1 | loss: 0.3823566
	speed: 1.2609s/iter; left time: 5965.3112s
	iters: 400, epoch: 1 | loss: 0.3205591
	speed: 1.2588s/iter; left time: 5829.4511s
	iters: 500, epoch: 1 | loss: 0.5695005
	speed: 1.2690s/iter; left time: 5749.7513s
Epoch: 1 cost time: 635.0231549739838
Epoch: 1, Steps: 503 | Train Loss: 0.4238432 Vali Loss: 0.2466122 Test Loss: 0.3403101
Validation loss decreased (inf --> 0.246612).  Saving model ...
The current model save path is: ./checkpoints/long_term_forecast_ETTh2_512_96_LDM4TS_ETTh2_ftM_sl512_ll48_pl96_dm128_fs1_2/checkpoint.pth
Updating learning rate to 0.001
	iters: 100, epoch: 2 | loss: 0.2460157
	speed: 5.8056s/iter; left time: 25707.0916s
	iters: 200, epoch: 2 | loss: 0.3526061
	speed: 1.3269s/iter; left time: 5742.7872s
	iters: 300, epoch: 2 | loss: 0.5554509
	speed: 1.3277s/iter; left time: 5613.3467s
	iters: 400, epoch: 2 | loss: 0.3998670
	speed: 1.3227s/iter; left time: 5460.2819s
	iters: 500, epoch: 2 | loss: 0.6597081
	speed: 1.3187s/iter; left time: 5311.6222s
Epoch: 2 cost time: 663.7018949985504
Epoch: 2, Steps: 503 | Train Loss: 0.3398605 Vali Loss: 0.3362421 Test Loss: 0.4971746
EarlyStopping counter: 1 out of 3
Updating learning rate to 0.0005
	iters: 100, epoch: 3 | loss: 0.1800226
	speed: 6.0282s/iter; left time: 23660.7474s
	iters: 200, epoch: 3 | loss: 0.1696399
	speed: 1.3285s/iter; left time: 5081.6591s
	iters: 300, epoch: 3 | loss: 0.1709053
	speed: 1.3280s/iter; left time: 4946.8174s
	iters: 400, epoch: 3 | loss: 0.2020965
	speed: 1.3303s/iter; left time: 4822.4353s
	iters: 500, epoch: 3 | loss: 0.1615803
	speed: 1.3288s/iter; left time: 4684.0171s
Epoch: 3 cost time: 668.9631288051605
Epoch: 3, Steps: 503 | Train Loss: 0.2705255 Vali Loss: 0.3212787 Test Loss: 0.5104812
EarlyStopping counter: 2 out of 3
Updating learning rate to 0.00025
	iters: 100, epoch: 4 | loss: 0.3568816
	speed: 6.0056s/iter; left time: 20551.0171s
	iters: 200, epoch: 4 | loss: 0.4505442
	speed: 1.3191s/iter; left time: 4382.0292s
	iters: 300, epoch: 4 | loss: 0.3475028
	speed: 1.3217s/iter; left time: 4258.5459s
	iters: 400, epoch: 4 | loss: 0.2565657
	speed: 1.3214s/iter; left time: 4125.2741s
	iters: 500, epoch: 4 | loss: 0.2448841
	speed: 1.3248s/iter; left time: 4003.6732s
Epoch: 4 cost time: 663.7946228981018
Epoch: 4, Steps: 503 | Train Loss: 0.2326855 Vali Loss: 0.3461126 Test Loss: 0.5529348
EarlyStopping counter: 3 out of 3
Early stopping
>>>>>>>testing : long_term_forecast_ETTh2_512_96_LDM4TS_ETTh2_ftM_sl512_ll48_pl96_dm128_fs1_2<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
test 2785
test shape: (2785, 96, 7) (2785, 96, 7)
test shape: (2785, 96, 7) (2785, 96, 7)
mse:0.3411284387111664, mae:0.39082449674606323, dtw:-999
True
Args in experiment:
[1mBasic Config[0m
  Task Name:          long_term_forecast  Is Training:        1                   
  Model ID:           ETTh2_512_192       Model:              LDM4TS              

[1mData Loader[0m
  Data:               ETTh2               Root Path:          ./dataset/ETT-small/
  Data Path:          ETTh2.csv           Features:           M                   
  Target:             OT                  Freq:               h                   
  Checkpoints:        ./checkpoints/      

[1mForecasting Task[0m
  Seq Len:            512                 Label Len:          48                  
  Pred Len:           192                 Seasonal Patterns:  Monthly             
  Inverse:            0                   

[1mModel Parameters[0m
  Top k:              5                   Num Kernels:        6                   
  Enc In:             7                   Dec In:             7                   
  C Out:              7                   d model:            128                 
  n heads:            8                   e layers:           2                   
  d layers:           1                   d FF:               768                 
  Moving Avg:         25                  Factor:             1                   
  Distil:             1                   Dropout:            0.1                 
  Embed:              timeF               Activation:         gelu                

[1mRun Parameters[0m
  Num Workers:        12                  Itr:                3                   
  Train Epochs:       10                  Batch Size:         16                  
  Patience:           3                   Learning Rate:      0.001               
  Des:                Exp                 Loss:               MSE                 
  Lradj:              type1               Use Amp:            0                   

[1mGPU[0m
  Use GPU:            1                   GPU:                0                   
  Use Multi GPU:      0                   Devices:            0,1,2,3             

[1mDe-stationary Projector Params[0m
  P Hidden Dims:      128, 128            P Hidden Layers:    2                   

Use GPU: cuda:0
dataset description: The Electricity Transformer Temperature (ETT) is a crucial indicator in the electric power long-term deployment. This dataset consists of 2 years data from two separated counties in China. To explore the granularity on the Long sequence time-series forecasting (LSTF) problem, different subsets are created, {ETTh1, ETTh2} for 1-hour-level and ETTm1 for 15-minutes-level. Each data point consists of the target value ”oil temperature” and 6 power load features. The train/val/test is 12/4/4 months.


Learnable model parameters: 6,508,069
Total model parameters: 309,126,412
>>>>>>>start training : long_term_forecast_ETTh2_512_192_LDM4TS_ETTh2_ftM_sl512_ll48_pl192_dm128_fs1_0>>>>>>>>>>>>>>>>>>>>>>>>>>
train 7937
val 2689
test 2689
	iters: 100, epoch: 1 | loss: 0.6751516
	speed: 1.3631s/iter; left time: 6639.5854s
	iters: 200, epoch: 1 | loss: 0.6009486
	speed: 1.3463s/iter; left time: 6423.3277s
	iters: 300, epoch: 1 | loss: 0.4678130
	speed: 1.3309s/iter; left time: 6216.5013s
	iters: 400, epoch: 1 | loss: 0.9322786
	speed: 1.3388s/iter; left time: 6119.5815s
Epoch: 1 cost time: 666.4277431964874
Epoch: 1, Steps: 497 | Train Loss: 0.4903255 Vali Loss: 0.3554439 Test Loss: 0.3583240
Validation loss decreased (inf --> 0.355444).  Saving model ...
The current model save path is: ./checkpoints/long_term_forecast_ETTh2_512_192_LDM4TS_ETTh2_ftM_sl512_ll48_pl192_dm128_fs1_0/checkpoint.pth
Updating learning rate to 0.001
	iters: 100, epoch: 2 | loss: 0.6302426
	speed: 7.2021s/iter; left time: 31501.9703s
	iters: 200, epoch: 2 | loss: 0.3064061
	speed: 1.3625s/iter; left time: 5823.3819s
	iters: 300, epoch: 2 | loss: 0.3317497
	speed: 1.3551s/iter; left time: 5656.0468s
	iters: 400, epoch: 2 | loss: 0.3173817
	speed: 1.3441s/iter; left time: 5475.9570s
Epoch: 2 cost time: 671.1376731395721
Epoch: 2, Steps: 497 | Train Loss: 0.3765596 Vali Loss: 0.4018420 Test Loss: 0.4694042
EarlyStopping counter: 1 out of 3
Updating learning rate to 0.0005
	iters: 100, epoch: 3 | loss: 0.2294354
	speed: 7.2024s/iter; left time: 27923.5747s
	iters: 200, epoch: 3 | loss: 0.2200426
	speed: 1.3492s/iter; left time: 5095.7499s
	iters: 300, epoch: 3 | loss: 0.4014902
	speed: 1.3475s/iter; left time: 4954.5947s
	iters: 400, epoch: 3 | loss: 0.1840291
	speed: 1.3447s/iter; left time: 4809.8239s
Epoch: 3 cost time: 668.0093834400177
Epoch: 3, Steps: 497 | Train Loss: 0.2963154 Vali Loss: 0.3945003 Test Loss: 0.5500928
EarlyStopping counter: 2 out of 3
Updating learning rate to 0.00025
	iters: 100, epoch: 4 | loss: 0.1852425
	speed: 7.1825s/iter; left time: 24276.8796s
	iters: 200, epoch: 4 | loss: 0.2702102
	speed: 1.3439s/iter; left time: 4408.0681s
	iters: 300, epoch: 4 | loss: 0.2928630
	speed: 1.3369s/iter; left time: 4251.3404s
	iters: 400, epoch: 4 | loss: 0.1862759
	speed: 1.3429s/iter; left time: 4136.2133s
Epoch: 4 cost time: 666.8461496829987
Epoch: 4, Steps: 497 | Train Loss: 0.2619383 Vali Loss: 0.3919403 Test Loss: 0.5563325
EarlyStopping counter: 3 out of 3
Early stopping
>>>>>>>testing : long_term_forecast_ETTh2_512_192_LDM4TS_ETTh2_ftM_sl512_ll48_pl192_dm128_fs1_0<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
test 2689
test shape: (2689, 192, 7) (2689, 192, 7)
test shape: (2689, 192, 7) (2689, 192, 7)
mse:0.35578393936157227, mae:0.40432116389274597, dtw:-999
Use GPU: cuda:0
dataset description: The Electricity Transformer Temperature (ETT) is a crucial indicator in the electric power long-term deployment. This dataset consists of 2 years data from two separated counties in China. To explore the granularity on the Long sequence time-series forecasting (LSTF) problem, different subsets are created, {ETTh1, ETTh2} for 1-hour-level and ETTm1 for 15-minutes-level. Each data point consists of the target value ”oil temperature” and 6 power load features. The train/val/test is 12/4/4 months.


Learnable model parameters: 6,508,069
Total model parameters: 309,126,412
>>>>>>>start training : long_term_forecast_ETTh2_512_192_LDM4TS_ETTh2_ftM_sl512_ll48_pl192_dm128_fs1_1>>>>>>>>>>>>>>>>>>>>>>>>>>
train 7937
val 2689
test 2689
	iters: 100, epoch: 1 | loss: 0.2675513
	speed: 1.3529s/iter; left time: 6590.0939s
	iters: 200, epoch: 1 | loss: 1.0164673
	speed: 1.3406s/iter; left time: 6395.9653s
	iters: 300, epoch: 1 | loss: 0.6619917
	speed: 1.3503s/iter; left time: 6307.0188s
	iters: 400, epoch: 1 | loss: 0.3071542
	speed: 1.3467s/iter; left time: 6155.8492s
Epoch: 1 cost time: 669.066680431366
Epoch: 1, Steps: 497 | Train Loss: 0.4893922 Vali Loss: 0.3215779 Test Loss: 0.3642445
Validation loss decreased (inf --> 0.321578).  Saving model ...
The current model save path is: ./checkpoints/long_term_forecast_ETTh2_512_192_LDM4TS_ETTh2_ftM_sl512_ll48_pl192_dm128_fs1_1/checkpoint.pth
Updating learning rate to 0.001
	iters: 100, epoch: 2 | loss: 0.6376958
	speed: 7.2074s/iter; left time: 31525.1877s
	iters: 200, epoch: 2 | loss: 0.3265574
	speed: 1.3350s/iter; left time: 5705.7185s
	iters: 300, epoch: 2 | loss: 0.4784655
	speed: 1.3307s/iter; left time: 5554.2345s
	iters: 400, epoch: 2 | loss: 0.6356830
	speed: 1.3309s/iter; left time: 5422.1850s
Epoch: 2 cost time: 662.5100719928741
Epoch: 2, Steps: 497 | Train Loss: 0.3707692 Vali Loss: 0.4326754 Test Loss: 0.6867328
EarlyStopping counter: 1 out of 3
Updating learning rate to 0.0005
	iters: 100, epoch: 3 | loss: 0.3999436
	speed: 7.1440s/iter; left time: 27697.2653s
	iters: 200, epoch: 3 | loss: 0.2686608
	speed: 1.3266s/iter; left time: 5010.7070s
	iters: 300, epoch: 3 | loss: 0.4069934
	speed: 1.3454s/iter; left time: 4946.9644s
	iters: 400, epoch: 3 | loss: 0.3277504
	speed: 1.3356s/iter; left time: 4777.4387s
Epoch: 3 cost time: 661.4704170227051
Epoch: 3, Steps: 497 | Train Loss: 0.2907067 Vali Loss: 0.3748975 Test Loss: 0.4675115
EarlyStopping counter: 2 out of 3
Updating learning rate to 0.00025
	iters: 100, epoch: 4 | loss: 0.2417500
	speed: 7.1687s/iter; left time: 24230.0546s
	iters: 200, epoch: 4 | loss: 0.2063214
	speed: 1.3349s/iter; left time: 4378.3471s
	iters: 300, epoch: 4 | loss: 0.2651913
	speed: 1.3386s/iter; left time: 4256.7485s
	iters: 400, epoch: 4 | loss: 0.3708074
	speed: 1.3416s/iter; left time: 4132.0125s
Epoch: 4 cost time: 665.3885204792023
Epoch: 4, Steps: 497 | Train Loss: 0.2614089 Vali Loss: 0.4109869 Test Loss: 0.5682935
EarlyStopping counter: 3 out of 3
Early stopping
>>>>>>>testing : long_term_forecast_ETTh2_512_192_LDM4TS_ETTh2_ftM_sl512_ll48_pl192_dm128_fs1_1<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
test 2689
test shape: (2689, 192, 7) (2689, 192, 7)
test shape: (2689, 192, 7) (2689, 192, 7)
mse:0.3620806932449341, mae:0.40111422538757324, dtw:-999
Use GPU: cuda:0
dataset description: The Electricity Transformer Temperature (ETT) is a crucial indicator in the electric power long-term deployment. This dataset consists of 2 years data from two separated counties in China. To explore the granularity on the Long sequence time-series forecasting (LSTF) problem, different subsets are created, {ETTh1, ETTh2} for 1-hour-level and ETTm1 for 15-minutes-level. Each data point consists of the target value ”oil temperature” and 6 power load features. The train/val/test is 12/4/4 months.


Learnable model parameters: 6,508,069
Total model parameters: 309,126,412
>>>>>>>start training : long_term_forecast_ETTh2_512_192_LDM4TS_ETTh2_ftM_sl512_ll48_pl192_dm128_fs1_2>>>>>>>>>>>>>>>>>>>>>>>>>>
train 7937
val 2689
test 2689
	iters: 100, epoch: 1 | loss: 0.3881780
	speed: 1.3360s/iter; left time: 6507.6665s
	iters: 200, epoch: 1 | loss: 0.4741919
	speed: 3.4179s/iter; left time: 16306.6396s
	iters: 300, epoch: 1 | loss: 0.3740838
	speed: 5.7275s/iter; left time: 26753.0107s
	iters: 400, epoch: 1 | loss: 0.4972012
	speed: 5.8155s/iter; left time: 26582.5108s
Epoch: 1 cost time: 2186.051036596298
Epoch: 1, Steps: 497 | Train Loss: 0.4878323 Vali Loss: 0.6644461 Test Loss: 0.8205698
Validation loss decreased (inf --> 0.664446).  Saving model ...
The current model save path is: ./checkpoints/long_term_forecast_ETTh2_512_192_LDM4TS_ETTh2_ftM_sl512_ll48_pl192_dm128_fs1_2/checkpoint.pth
Updating learning rate to 0.001
	iters: 100, epoch: 2 | loss: 0.2560419
	speed: 30.8045s/iter; left time: 134738.9461s
	iters: 200, epoch: 2 | loss: 0.2549532
	speed: 5.7988s/iter; left time: 24784.2453s
	iters: 300, epoch: 2 | loss: 0.2837137
	speed: 5.8153s/iter; left time: 24272.9076s
	iters: 400, epoch: 2 | loss: 0.2911131
	speed: 5.8527s/iter; left time: 23843.9861s
Epoch: 2 cost time: 2884.655707836151
Epoch: 2, Steps: 497 | Train Loss: 0.3674281 Vali Loss: 0.3589229 Test Loss: 0.4729927
Validation loss decreased (0.664446 --> 0.358923).  Saving model ...
The current model save path is: ./checkpoints/long_term_forecast_ETTh2_512_192_LDM4TS_ETTh2_ftM_sl512_ll48_pl192_dm128_fs1_2/checkpoint.pth
Updating learning rate to 0.0005
	iters: 100, epoch: 3 | loss: 0.2475623
	speed: 30.9760s/iter; left time: 120093.7642s
	iters: 200, epoch: 3 | loss: 0.1943621
	speed: 5.7438s/iter; left time: 21694.4241s
	iters: 300, epoch: 3 | loss: 0.4974675
	speed: 5.7474s/iter; left time: 21133.0779s
	iters: 400, epoch: 3 | loss: 0.3545242
	speed: 5.7646s/iter; left time: 20619.9050s
Epoch: 3 cost time: 2861.840504169464
Epoch: 3, Steps: 497 | Train Loss: 0.2888618 Vali Loss: 0.4139483 Test Loss: 0.5840520
EarlyStopping counter: 1 out of 3
Updating learning rate to 0.00025
	iters: 100, epoch: 4 | loss: 0.1872490
	speed: 30.7720s/iter; left time: 104009.2063s
	iters: 200, epoch: 4 | loss: 0.1709717
	speed: 5.7260s/iter; left time: 18781.1248s
	iters: 300, epoch: 4 | loss: 0.1921567
	speed: 5.8431s/iter; left time: 18580.9538s
	iters: 400, epoch: 4 | loss: 0.2481350
	speed: 5.8085s/iter; left time: 17890.2578s
Epoch: 4 cost time: 2867.7342150211334
Epoch: 4, Steps: 497 | Train Loss: 0.2579076 Vali Loss: 0.4079786 Test Loss: 0.4911484
EarlyStopping counter: 2 out of 3
Updating learning rate to 0.000125
	iters: 100, epoch: 5 | loss: 0.2041530
	speed: 31.8741s/iter; left time: 91893.0647s
	iters: 200, epoch: 5 | loss: 0.1999886
	speed: 25.8876s/iter; left time: 72045.3025s
	iters: 300, epoch: 5 | loss: 0.3109970
	speed: 25.9222s/iter; left time: 69549.3415s
	iters: 400, epoch: 5 | loss: 0.1843138
	speed: 26.0377s/iter; left time: 67255.3643s
Epoch: 5 cost time: 10947.383964776993
Epoch: 5, Steps: 497 | Train Loss: 0.2400087 Vali Loss: 0.4084429 Test Loss: 0.4768650
EarlyStopping counter: 3 out of 3
Early stopping
>>>>>>>testing : long_term_forecast_ETTh2_512_192_LDM4TS_ETTh2_ftM_sl512_ll48_pl192_dm128_fs1_2<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
test 2689
test shape: (2689, 192, 7) (2689, 192, 7)
test shape: (2689, 192, 7) (2689, 192, 7)
mse:0.4659026861190796, mae:0.4664061963558197, dtw:-999
True
Args in experiment:
[1mBasic Config[0m
  Task Name:          long_term_forecast  Is Training:        1                   
  Model ID:           ETTh2_512_336       Model:              LDM4TS              

[1mData Loader[0m
  Data:               ETTh2               Root Path:          ./dataset/ETT-small/
  Data Path:          ETTh2.csv           Features:           M                   
  Target:             OT                  Freq:               h                   
  Checkpoints:        ./checkpoints/      

[1mForecasting Task[0m
  Seq Len:            512                 Label Len:          48                  
  Pred Len:           336                 Seasonal Patterns:  Monthly             
  Inverse:            0                   

[1mModel Parameters[0m
  Top k:              5                   Num Kernels:        6                   
  Enc In:             7                   Dec In:             7                   
  C Out:              7                   d model:            128                 
  n heads:            8                   e layers:           2                   
  d layers:           1                   d FF:               768                 
  Moving Avg:         25                  Factor:             1                   
  Distil:             1                   Dropout:            0.1                 
  Embed:              timeF               Activation:         gelu                

[1mRun Parameters[0m
  Num Workers:        12                  Itr:                3                   
  Train Epochs:       10                  Batch Size:         16                  
  Patience:           3                   Learning Rate:      0.001               
  Des:                Exp                 Loss:               MSE                 
  Lradj:              type1               Use Amp:            0                   

[1mGPU[0m
  Use GPU:            1                   GPU:                0                   
  Use Multi GPU:      0                   Devices:            0,1,2,3             

[1mDe-stationary Projector Params[0m
  P Hidden Dims:      128, 128            P Hidden Layers:    2                   

Use GPU: cuda:0
dataset description: The Electricity Transformer Temperature (ETT) is a crucial indicator in the electric power long-term deployment. This dataset consists of 2 years data from two separated counties in China. To explore the granularity on the Long sequence time-series forecasting (LSTF) problem, different subsets are created, {ETTh1, ETTh2} for 1-hour-level and ETTm1 for 15-minutes-level. Each data point consists of the target value ”oil temperature” and 6 power load features. The train/val/test is 12/4/4 months.


Learnable model parameters: 7,692,181
Total model parameters: 310,310,524
>>>>>>>start training : long_term_forecast_ETTh2_512_336_LDM4TS_ETTh2_ftM_sl512_ll48_pl336_dm128_fs1_0>>>>>>>>>>>>>>>>>>>>>>>>>>
train 7793
val 2545
test 2545
	iters: 100, epoch: 1 | loss: 0.8788278
	speed: 7.3007s/iter; left time: 34904.7125s
	iters: 200, epoch: 1 | loss: 0.5771535
	speed: 6.8685s/iter; left time: 32151.4458s
	iters: 300, epoch: 1 | loss: 0.3959562
	speed: 7.0922s/iter; left time: 32489.4586s
	iters: 400, epoch: 1 | loss: 0.8197092
	speed: 7.4286s/iter; left time: 33287.6690s
Epoch: 1 cost time: 3474.8141860961914
Epoch: 1, Steps: 488 | Train Loss: 0.5516983 Vali Loss: 0.4761586 Test Loss: 0.4430574
Validation loss decreased (inf --> 0.476159).  Saving model ...
The current model save path is: ./checkpoints/long_term_forecast_ETTh2_512_336_LDM4TS_ETTh2_ftM_sl512_ll48_pl336_dm128_fs1_0/checkpoint.pth
Updating learning rate to 0.001
	iters: 100, epoch: 2 | loss: 0.2422258
	speed: 36.2927s/iter; left time: 155804.7269s
	iters: 200, epoch: 2 | loss: 0.7228764
	speed: 7.4407s/iter; left time: 31199.0158s
	iters: 300, epoch: 2 | loss: 0.3000397
	speed: 7.1053s/iter; left time: 29081.9739s
	iters: 400, epoch: 2 | loss: 0.4695044
	speed: 7.1045s/iter; left time: 28368.2004s
Epoch: 2 cost time: 3518.9159593582153
Epoch: 2, Steps: 488 | Train Loss: 0.4393240 Vali Loss: 0.5246802 Test Loss: 0.4312187
EarlyStopping counter: 1 out of 3
Updating learning rate to 0.0005
	iters: 100, epoch: 3 | loss: 0.3228760
	speed: 36.5735s/iter; left time: 139162.1148s
	iters: 200, epoch: 3 | loss: 0.3554177
	speed: 21.9195s/iter; left time: 81211.8041s
	iters: 300, epoch: 3 | loss: 0.3168622
	speed: 25.7165s/iter; left time: 92708.0614s
	iters: 400, epoch: 3 | loss: 0.3303196
	speed: 25.5008s/iter; left time: 89380.1568s
Epoch: 3 cost time: 10258.88413643837
Epoch: 3, Steps: 488 | Train Loss: 0.3507531 Vali Loss: 0.5381891 Test Loss: 0.6405184
EarlyStopping counter: 2 out of 3
Updating learning rate to 0.00025
	iters: 100, epoch: 4 | loss: 0.2542929
	speed: 128.0687s/iter; left time: 424803.7906s
	iters: 200, epoch: 4 | loss: 0.2988062
	speed: 25.7128s/iter; left time: 82718.1026s
	iters: 300, epoch: 4 | loss: 0.2443340
	speed: 25.5543s/iter; left time: 79652.7456s
	iters: 400, epoch: 4 | loss: 0.2417269
	speed: 25.5464s/iter; left time: 77073.5500s
Epoch: 4 cost time: 12411.038111686707
Epoch: 4, Steps: 488 | Train Loss: 0.3106564 Vali Loss: 0.5077660 Test Loss: 0.5846378
EarlyStopping counter: 3 out of 3
Early stopping
>>>>>>>testing : long_term_forecast_ETTh2_512_336_LDM4TS_ETTh2_ftM_sl512_ll48_pl336_dm128_fs1_0<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
test 2545
test shape: (2545, 336, 7) (2545, 336, 7)
test shape: (2545, 336, 7) (2545, 336, 7)
mse:0.4383232891559601, mae:0.46147048473358154, dtw:-999
Use GPU: cuda:0
dataset description: The Electricity Transformer Temperature (ETT) is a crucial indicator in the electric power long-term deployment. This dataset consists of 2 years data from two separated counties in China. To explore the granularity on the Long sequence time-series forecasting (LSTF) problem, different subsets are created, {ETTh1, ETTh2} for 1-hour-level and ETTm1 for 15-minutes-level. Each data point consists of the target value ”oil temperature” and 6 power load features. The train/val/test is 12/4/4 months.


Learnable model parameters: 7,692,181
Total model parameters: 310,310,524
>>>>>>>start training : long_term_forecast_ETTh2_512_336_LDM4TS_ETTh2_ftM_sl512_ll48_pl336_dm128_fs1_1>>>>>>>>>>>>>>>>>>>>>>>>>>
train 7793
val 2545
test 2545
	iters: 100, epoch: 1 | loss: 0.7179471
	speed: 25.2876s/iter; left time: 120899.9461s
	iters: 200, epoch: 1 | loss: 0.5240275
	speed: 25.3139s/iter; left time: 118494.5692s
	iters: 300, epoch: 1 | loss: 0.8312432
	speed: 25.4682s/iter; left time: 116669.8071s
	iters: 400, epoch: 1 | loss: 0.5077749
	speed: 21.5795s/iter; left time: 96697.6032s
Epoch: 1 cost time: 10401.334866762161
Epoch: 1, Steps: 488 | Train Loss: 0.5437776 Vali Loss: 0.4815962 Test Loss: 0.4728443
Validation loss decreased (inf --> 0.481596).  Saving model ...
The current model save path is: ./checkpoints/long_term_forecast_ETTh2_512_336_LDM4TS_ETTh2_ftM_sl512_ll48_pl336_dm128_fs1_1/checkpoint.pth
Updating learning rate to 0.001
	iters: 100, epoch: 2 | loss: 0.2552292
	speed: 36.2557s/iter; left time: 155645.9107s
	iters: 200, epoch: 2 | loss: 0.3630140
	speed: 7.0220s/iter; left time: 29443.1065s
	iters: 300, epoch: 2 | loss: 0.5098184
	speed: 7.3959s/iter; left time: 30271.2536s
	iters: 400, epoch: 2 | loss: 0.3041973
	speed: 7.0050s/iter; left time: 27971.0721s
Epoch: 2 cost time: 3464.7269735336304
Epoch: 2, Steps: 488 | Train Loss: 0.4192595 Vali Loss: 0.5657244 Test Loss: 0.5724373
EarlyStopping counter: 1 out of 3
Updating learning rate to 0.0005
	iters: 100, epoch: 3 | loss: 0.2787701
	speed: 36.2163s/iter; left time: 137803.0840s
	iters: 200, epoch: 3 | loss: 0.5739112
	speed: 6.9858s/iter; left time: 25882.5614s
	iters: 300, epoch: 3 | loss: 0.3265834
	speed: 7.0894s/iter; left time: 25557.4120s
	iters: 400, epoch: 3 | loss: 0.2344082
	speed: 7.3489s/iter; left time: 25758.0021s
Epoch: 3 cost time: 3487.7689464092255
Epoch: 3, Steps: 488 | Train Loss: 0.3362719 Vali Loss: 0.5075618 Test Loss: 0.6373296
EarlyStopping counter: 2 out of 3
Updating learning rate to 0.00025
	iters: 100, epoch: 4 | loss: 0.2087666
	speed: 35.9621s/iter; left time: 119286.3471s
	iters: 200, epoch: 4 | loss: 0.1936804
	speed: 7.3493s/iter; left time: 23642.7101s
	iters: 300, epoch: 4 | loss: 0.3121388
	speed: 7.0288s/iter; left time: 21908.7320s
	iters: 400, epoch: 4 | loss: 0.3278877
	speed: 7.0400s/iter; left time: 21239.7095s
Epoch: 4 cost time: 3493.4517793655396
