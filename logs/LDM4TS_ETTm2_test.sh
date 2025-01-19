nohup: ignoring input
True
Args in experiment:
[1mBasic Config[0m
  Task Name:          long_term_forecast  Is Training:        1                   
  Model ID:           ETTm2_96_96         Model:              LDM4TS              

[1mData Loader[0m
  Data:               ETTm2               Root Path:          ./dataset/ETT-small/
  Data Path:          ETTm2.csv           Features:           M                   
  Target:             OT                  Freq:               h                   
  Checkpoints:        ./checkpoints/      

[1mForecasting Task[0m
  Seq Len:            96                  Label Len:          48                  
  Pred Len:           96                  Seasonal Patterns:  Monthly             
  Inverse:            0                   

[1mModel Parameters[0m
  Top k:              5                   Num Kernels:        6                   
  Enc In:             7                   Dec In:             7                   
  C Out:              7                   d model:            128                 
  n heads:            8                   e layers:           2                   
  d layers:           1                   d FF:               768                 
  Moving Avg:         25                  Factor:             3                   
  Distil:             1                   Dropout:            0.1                 
  Embed:              timeF               Activation:         gelu                

[1mRun Parameters[0m
  Num Workers:        12                  Itr:                3                   
  Train Epochs:       10                  Batch Size:         32                  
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


Learnable model parameters: 4,334,213
Total model parameters: 306,952,556
>>>>>>>start training : long_term_forecast_ETTm2_96_96_LDM4TS_ETTm2_ftM_sl96_ll48_pl96_dm128_fs1_0>>>>>>>>>>>>>>>>>>>>>>>>>>
train 34369
val 11425
test 11425
	iters: 100, epoch: 1 | loss: 0.1611614
	speed: 2.3082s/iter; left time: 24585.1133s
	iters: 200, epoch: 1 | loss: 0.1953522
	speed: 2.3856s/iter; left time: 25170.4164s
	iters: 300, epoch: 1 | loss: 0.1758115
	speed: 2.2694s/iter; left time: 23718.0195s
	iters: 400, epoch: 1 | loss: 0.2468533
	speed: 2.3739s/iter; left time: 24572.4327s
	iters: 500, epoch: 1 | loss: 0.2514933
	speed: 2.2879s/iter; left time: 23452.8086s
	iters: 600, epoch: 1 | loss: 0.1190024
	speed: 2.3760s/iter; left time: 24118.6463s
	iters: 700, epoch: 1 | loss: 0.2435672
	speed: 2.2678s/iter; left time: 22793.5193s
	iters: 800, epoch: 1 | loss: 0.1659003
	speed: 2.3636s/iter; left time: 23520.6596s
	iters: 900, epoch: 1 | loss: 0.5611952
	speed: 2.2721s/iter; left time: 22382.3073s
	iters: 1000, epoch: 1 | loss: 0.2063342
	speed: 2.3775s/iter; left time: 23183.2315s
Epoch: 1 cost time: 2494.111413002014
Epoch: 1, Steps: 1075 | Train Loss: 0.2353790 Vali Loss: 0.1561329 Test Loss: 0.2522085
Validation loss decreased (inf --> 0.156133).  Saving model ...
The current model save path is: ./checkpoints/long_term_forecast_ETTm2_96_96_LDM4TS_ETTm2_ftM_sl96_ll48_pl96_dm128_fs1_0/checkpoint.pth
Updating learning rate to 0.001
	iters: 100, epoch: 2 | loss: 0.1284261
	speed: 20.7831s/iter; left time: 199019.3391s
	iters: 200, epoch: 2 | loss: 0.1863202
	speed: 2.3823s/iter; left time: 22574.4320s
	iters: 300, epoch: 2 | loss: 0.4243196
	speed: 2.2522s/iter; left time: 21116.7721s
	iters: 400, epoch: 2 | loss: 0.1670342
	speed: 2.3781s/iter; left time: 22059.3821s
	iters: 500, epoch: 2 | loss: 0.3315587
	speed: 2.2622s/iter; left time: 20757.9529s
	iters: 600, epoch: 2 | loss: 0.2440991
	speed: 2.3749s/iter; left time: 21554.7109s
	iters: 700, epoch: 2 | loss: 0.2325104
	speed: 2.2537s/iter; left time: 20229.4854s
	iters: 800, epoch: 2 | loss: 0.1998269
	speed: 2.3491s/iter; left time: 20850.6727s
	iters: 900, epoch: 2 | loss: 0.3524969
	speed: 2.2787s/iter; left time: 19997.7585s
	iters: 1000, epoch: 2 | loss: 0.1761224
	speed: 2.3113s/iter; left time: 20053.1790s
Epoch: 2 cost time: 2480.1552052497864
Epoch: 2, Steps: 1075 | Train Loss: 0.2237795 Vali Loss: 0.1373400 Test Loss: 0.2102278
Validation loss decreased (0.156133 --> 0.137340).  Saving model ...
The current model save path is: ./checkpoints/long_term_forecast_ETTm2_96_96_LDM4TS_ETTm2_ftM_sl96_ll48_pl96_dm128_fs1_0/checkpoint.pth
Updating learning rate to 0.0005
	iters: 100, epoch: 3 | loss: 0.2592582
	speed: 9.5955s/iter; left time: 81571.2505s
	iters: 200, epoch: 3 | loss: 0.2397461
	speed: 0.6848s/iter; left time: 5752.8171s
	iters: 300, epoch: 3 | loss: 0.1583479
	speed: 0.6837s/iter; left time: 5675.7532s
	iters: 400, epoch: 3 | loss: 0.2538461
	speed: 0.6824s/iter; left time: 5596.5707s
	iters: 500, epoch: 3 | loss: 0.1694469
	speed: 0.6813s/iter; left time: 5519.2486s
	iters: 600, epoch: 3 | loss: 0.2961822
	speed: 0.6828s/iter; left time: 5462.9276s
	iters: 700, epoch: 3 | loss: 0.1413330
	speed: 0.6826s/iter; left time: 5393.4701s
	iters: 800, epoch: 3 | loss: 0.2537926
	speed: 0.6831s/iter; left time: 5328.8045s
	iters: 900, epoch: 3 | loss: 0.2016203
	speed: 0.6809s/iter; left time: 5243.2711s
	iters: 1000, epoch: 3 | loss: 0.2273661
	speed: 0.6814s/iter; left time: 5179.2631s
Epoch: 3 cost time: 734.1403067111969
Epoch: 3, Steps: 1075 | Train Loss: 0.2108631 Vali Loss: 0.1548612 Test Loss: 0.2606428
EarlyStopping counter: 1 out of 3
Updating learning rate to 0.00025
	iters: 100, epoch: 4 | loss: 0.1513360
	speed: 6.2584s/iter; left time: 46474.6236s
	iters: 200, epoch: 4 | loss: 0.2842787
	speed: 0.6903s/iter; left time: 5057.2843s
	iters: 300, epoch: 4 | loss: 0.2578557
	speed: 0.6985s/iter; left time: 5047.5412s
	iters: 400, epoch: 4 | loss: 0.2725744
	speed: 0.7012s/iter; left time: 4996.9143s
	iters: 500, epoch: 4 | loss: 0.1094721
	speed: 0.6880s/iter; left time: 4833.5624s
	iters: 600, epoch: 4 | loss: 0.2729015
	speed: 0.6906s/iter; left time: 4783.1415s
	iters: 700, epoch: 4 | loss: 0.1552626
	speed: 0.6887s/iter; left time: 4700.7362s
	iters: 800, epoch: 4 | loss: 0.1883546
	speed: 0.6883s/iter; left time: 4629.7679s
	iters: 900, epoch: 4 | loss: 0.1816125
	speed: 0.6895s/iter; left time: 4568.3026s
	iters: 1000, epoch: 4 | loss: 0.3842469
	speed: 0.6885s/iter; left time: 4493.3386s
Epoch: 4 cost time: 742.9414265155792
Epoch: 4, Steps: 1075 | Train Loss: 0.2018196 Vali Loss: 0.1562780 Test Loss: 0.2691275
EarlyStopping counter: 2 out of 3
Updating learning rate to 0.000125
	iters: 100, epoch: 5 | loss: 0.2742350
	speed: 6.2964s/iter; left time: 39988.2993s
	iters: 200, epoch: 5 | loss: 0.1445749
	speed: 0.6845s/iter; left time: 4278.5429s
	iters: 300, epoch: 5 | loss: 0.4897326
	speed: 0.6876s/iter; left time: 4229.5798s
	iters: 400, epoch: 5 | loss: 0.2077961
	speed: 0.6852s/iter; left time: 4146.4287s
	iters: 500, epoch: 5 | loss: 0.2725771
	speed: 0.6848s/iter; left time: 4075.4359s
	iters: 600, epoch: 5 | loss: 0.1463253
	speed: 0.6905s/iter; left time: 4040.2477s
	iters: 700, epoch: 5 | loss: 0.3004799
	speed: 3.2310s/iter; left time: 18581.6790s
	iters: 800, epoch: 5 | loss: 0.1353470
	speed: 4.3248s/iter; left time: 24439.5611s
	iters: 900, epoch: 5 | loss: 0.2517323
	speed: 4.3613s/iter; left time: 24209.7153s
	iters: 1000, epoch: 5 | loss: 0.1292685
	speed: 4.3313s/iter; left time: 23610.0453s
Epoch: 5 cost time: 2328.441872358322
Epoch: 5, Steps: 1075 | Train Loss: 0.1976764 Vali Loss: 0.1813711 Test Loss: 0.3474784
EarlyStopping counter: 3 out of 3
Early stopping
>>>>>>>testing : long_term_forecast_ETTm2_96_96_LDM4TS_ETTm2_ftM_sl96_ll48_pl96_dm128_fs1_0<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
test 11425
test shape: (11425, 96, 7) (11425, 96, 7)
test shape: (11425, 96, 7) (11425, 96, 7)
mse:0.21062859892845154, mae:0.2910356819629669, dtw:-999
Use GPU: cuda:0
dataset description: The Electricity Transformer Temperature (ETT) is a crucial indicator in the electric power long-term deployment. This dataset consists of 2 years data from two separated counties in China. To explore the granularity on the Long sequence time-series forecasting (LSTF) problem, different subsets are created, {ETTh1, ETTh2} for 1-hour-level and ETTm1 for 15-minutes-level. Each data point consists of the target value ”oil temperature” and 6 power load features. The train/val/test is 12/4/4 months.


Learnable model parameters: 4,334,213
Total model parameters: 306,952,556
>>>>>>>start training : long_term_forecast_ETTm2_96_96_LDM4TS_ETTm2_ftM_sl96_ll48_pl96_dm128_fs1_1>>>>>>>>>>>>>>>>>>>>>>>>>>
train 34369
val 11425
test 11425
	iters: 100, epoch: 1 | loss: 0.1984351
	speed: 4.0300s/iter; left time: 42923.9581s
	iters: 200, epoch: 1 | loss: 0.6930630
	speed: 4.2773s/iter; left time: 45129.3384s
	iters: 300, epoch: 1 | loss: 0.3035540
	speed: 4.3215s/iter; left time: 45163.5298s
	iters: 400, epoch: 1 | loss: 0.3325500
	speed: 4.3481s/iter; left time: 45007.4472s
	iters: 500, epoch: 1 | loss: 0.2841711
	speed: 3.9948s/iter; left time: 40950.4224s
	iters: 600, epoch: 1 | loss: 0.1518678
	speed: 4.3497s/iter; left time: 44153.7748s
	iters: 700, epoch: 1 | loss: 0.2026215
	speed: 4.3666s/iter; left time: 43889.1866s
	iters: 800, epoch: 1 | loss: 0.1846397
	speed: 4.3557s/iter; left time: 43343.7829s
	iters: 900, epoch: 1 | loss: 0.2071942
	speed: 4.0169s/iter; left time: 39570.3640s
	iters: 1000, epoch: 1 | loss: 0.1285039
	speed: 4.3282s/iter; left time: 42204.3827s
Epoch: 1 cost time: 4557.122752428055
Epoch: 1, Steps: 1075 | Train Loss: 0.2355832 Vali Loss: 0.1406732 Test Loss: 0.2097352
Validation loss decreased (inf --> 0.140673).  Saving model ...
The current model save path is: ./checkpoints/long_term_forecast_ETTm2_96_96_LDM4TS_ETTm2_ftM_sl96_ll48_pl96_dm128_fs1_1/checkpoint.pth
Updating learning rate to 0.001
	iters: 100, epoch: 2 | loss: 0.1659748
	speed: 38.1434s/iter; left time: 365261.1264s
	iters: 200, epoch: 2 | loss: 0.2084701
	speed: 4.3417s/iter; left time: 41141.6368s
	iters: 300, epoch: 2 | loss: 0.2226489
	speed: 4.0202s/iter; left time: 37693.6227s
	iters: 400, epoch: 2 | loss: 0.3364008
	speed: 4.3910s/iter; left time: 40731.1908s
	iters: 500, epoch: 2 | loss: 0.1709906
	speed: 4.4077s/iter; left time: 40444.7698s
	iters: 600, epoch: 2 | loss: 0.1609275
	speed: 4.2893s/iter; left time: 38930.1196s
	iters: 700, epoch: 2 | loss: 0.1471515
	speed: 4.0896s/iter; left time: 36708.0229s
	iters: 800, epoch: 2 | loss: 0.2330445
	speed: 4.3908s/iter; left time: 38973.0152s
	iters: 900, epoch: 2 | loss: 0.1994996
	speed: 4.3440s/iter; left time: 38122.8658s
	iters: 1000, epoch: 2 | loss: 0.2177136
	speed: 4.1737s/iter; left time: 36210.6918s
Epoch: 2 cost time: 4593.193223953247
Epoch: 2, Steps: 1075 | Train Loss: 0.2173156 Vali Loss: 0.1378132 Test Loss: 0.2077395
Validation loss decreased (0.140673 --> 0.137813).  Saving model ...
The current model save path is: ./checkpoints/long_term_forecast_ETTm2_96_96_LDM4TS_ETTm2_ftM_sl96_ll48_pl96_dm128_fs1_1/checkpoint.pth
Updating learning rate to 0.0005
	iters: 100, epoch: 3 | loss: 0.1409321
	speed: 38.2262s/iter; left time: 324960.6301s
	iters: 200, epoch: 3 | loss: 0.2074088
	speed: 4.4091s/iter; left time: 37040.5414s
	iters: 300, epoch: 3 | loss: 0.2050054
	speed: 4.4195s/iter; left time: 36686.6371s
	iters: 400, epoch: 3 | loss: 0.2748160
	speed: 4.0985s/iter; left time: 33611.9763s
	iters: 500, epoch: 3 | loss: 0.1819627
	speed: 4.4168s/iter; left time: 35780.3548s
	iters: 600, epoch: 3 | loss: 0.6599079
	speed: 4.4251s/iter; left time: 35405.3589s
	iters: 700, epoch: 3 | loss: 0.1119080
	speed: 4.4270s/iter; left time: 34977.3501s
	iters: 800, epoch: 3 | loss: 0.1493603
	speed: 4.1106s/iter; left time: 32066.4713s
	iters: 900, epoch: 3 | loss: 0.1676777
	speed: 4.4770s/iter; left time: 34477.0193s
	iters: 1000, epoch: 3 | loss: 0.1690623
	speed: 4.4123s/iter; left time: 33537.6137s
Epoch: 3 cost time: 4686.091590881348
Epoch: 3, Steps: 1075 | Train Loss: 0.2087408 Vali Loss: 0.1853930 Test Loss: 0.3696575
EarlyStopping counter: 1 out of 3
Updating learning rate to 0.00025
	iters: 100, epoch: 4 | loss: 0.1696038
	speed: 38.5422s/iter; left time: 286214.4052s
	iters: 200, epoch: 4 | loss: 0.1237959
	speed: 4.0510s/iter; left time: 29677.4710s
	iters: 300, epoch: 4 | loss: 0.4177336
	speed: 4.3623s/iter; left time: 31521.8702s
	iters: 400, epoch: 4 | loss: 0.1126622
	speed: 4.3269s/iter; left time: 30833.5327s
	iters: 500, epoch: 4 | loss: 0.3366697
	speed: 4.4026s/iter; left time: 30932.5285s
	iters: 600, epoch: 4 | loss: 0.1426069
	speed: 4.0190s/iter; left time: 27835.2753s
	iters: 700, epoch: 4 | loss: 0.2563495
	speed: 4.4176s/iter; left time: 30154.5912s
	iters: 800, epoch: 4 | loss: 0.1330540
	speed: 4.4053s/iter; left time: 29629.8721s
	iters: 900, epoch: 4 | loss: 0.2099446
	speed: 4.3038s/iter; left time: 28516.8321s
	iters: 1000, epoch: 4 | loss: 0.1410257
	speed: 4.0294s/iter; left time: 26295.8117s
Epoch: 4 cost time: 4591.104034423828
Epoch: 4, Steps: 1075 | Train Loss: 0.2002373 Vali Loss: 0.1629320 Test Loss: 0.2874749
EarlyStopping counter: 2 out of 3
Updating learning rate to 0.000125
	iters: 100, epoch: 5 | loss: 0.2864695
	speed: 38.3830s/iter; left time: 243770.2489s
	iters: 200, epoch: 5 | loss: 0.2369372
	speed: 4.4268s/iter; left time: 27672.0730s
	iters: 300, epoch: 5 | loss: 0.2372065
	speed: 4.0659s/iter; left time: 25009.5661s
	iters: 400, epoch: 5 | loss: 0.1928463
	speed: 4.3530s/iter; left time: 26340.1098s
	iters: 500, epoch: 5 | loss: 0.1995161
	speed: 4.4202s/iter; left time: 26304.9042s
	iters: 600, epoch: 5 | loss: 0.1846016
	speed: 4.3814s/iter; left time: 25635.6610s
	iters: 700, epoch: 5 | loss: 0.2029082
	speed: 4.0510s/iter; left time: 23297.1784s
	iters: 800, epoch: 5 | loss: 0.1379183
	speed: 4.4300s/iter; left time: 25033.7433s
	iters: 900, epoch: 5 | loss: 0.1811896
	speed: 4.3981s/iter; left time: 24413.8647s
	iters: 1000, epoch: 5 | loss: 0.5039188
	speed: 4.4028s/iter; left time: 23999.7441s
Epoch: 5 cost time: 4634.043330907822
Epoch: 5, Steps: 1075 | Train Loss: 0.1965107 Vali Loss: 0.1548260 Test Loss: 0.2671835
EarlyStopping counter: 3 out of 3
Early stopping
>>>>>>>testing : long_term_forecast_ETTm2_96_96_LDM4TS_ETTm2_ftM_sl96_ll48_pl96_dm128_fs1_1<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
test 11425
test shape: (11425, 96, 7) (11425, 96, 7)
test shape: (11425, 96, 7) (11425, 96, 7)
mse:0.20822320878505707, mae:0.28935515880584717, dtw:-999
Use GPU: cuda:0
dataset description: The Electricity Transformer Temperature (ETT) is a crucial indicator in the electric power long-term deployment. This dataset consists of 2 years data from two separated counties in China. To explore the granularity on the Long sequence time-series forecasting (LSTF) problem, different subsets are created, {ETTh1, ETTh2} for 1-hour-level and ETTm1 for 15-minutes-level. Each data point consists of the target value ”oil temperature” and 6 power load features. The train/val/test is 12/4/4 months.


Learnable model parameters: 4,334,213
Total model parameters: 306,952,556
>>>>>>>start training : long_term_forecast_ETTm2_96_96_LDM4TS_ETTm2_ftM_sl96_ll48_pl96_dm128_fs1_2>>>>>>>>>>>>>>>>>>>>>>>>>>
train 34369
val 11425
test 11425
	iters: 100, epoch: 1 | loss: 0.3530295
	speed: 4.0577s/iter; left time: 43218.2248s
	iters: 200, epoch: 1 | loss: 0.1811664
	speed: 4.2684s/iter; left time: 45035.3759s
	iters: 300, epoch: 1 | loss: 0.1480527
	speed: 4.3074s/iter; left time: 45016.7021s
	iters: 400, epoch: 1 | loss: 0.3252085
	speed: 4.2991s/iter; left time: 44499.6737s
	iters: 500, epoch: 1 | loss: 0.3764639
	speed: 3.9993s/iter; left time: 40996.3999s
	iters: 600, epoch: 1 | loss: 0.2125009
	speed: 4.3300s/iter; left time: 43954.2158s
	iters: 700, epoch: 1 | loss: 0.1540152
	speed: 4.3345s/iter; left time: 43565.9633s
	iters: 800, epoch: 1 | loss: 0.2104039
	speed: 4.2649s/iter; left time: 42439.7818s
	iters: 900, epoch: 1 | loss: 0.1917010
	speed: 3.9678s/iter; left time: 39087.1200s
	iters: 1000, epoch: 1 | loss: 0.1956296
	speed: 4.3214s/iter; left time: 42138.4518s
Epoch: 1 cost time: 4534.68191075325
Epoch: 1, Steps: 1075 | Train Loss: 0.2349855 Vali Loss: 0.1547254 Test Loss: 0.2515805
Validation loss decreased (inf --> 0.154725).  Saving model ...
The current model save path is: ./checkpoints/long_term_forecast_ETTm2_96_96_LDM4TS_ETTm2_ftM_sl96_ll48_pl96_dm128_fs1_2/checkpoint.pth
Updating learning rate to 0.001
	iters: 100, epoch: 2 | loss: 0.2075624
	speed: 38.5757s/iter; left time: 369401.2089s
	iters: 200, epoch: 2 | loss: 0.1201694
	speed: 4.4021s/iter; left time: 41714.0553s
	iters: 300, epoch: 2 | loss: 0.2084527
	speed: 4.0866s/iter; left time: 38315.7500s
	iters: 400, epoch: 2 | loss: 0.2481166
	speed: 4.4292s/iter; left time: 41085.3768s
	iters: 500, epoch: 2 | loss: 0.1212610
	speed: 4.3673s/iter; left time: 40074.4914s
	iters: 600, epoch: 2 | loss: 0.1682506
	speed: 4.3796s/iter; left time: 39749.3045s
	iters: 700, epoch: 2 | loss: 0.1793110
	speed: 4.0845s/iter; left time: 36662.2688s
	iters: 800, epoch: 2 | loss: 0.1153398
	speed: 4.3951s/iter; left time: 39011.1665s
	iters: 900, epoch: 2 | loss: 0.1393993
	speed: 4.4091s/iter; left time: 38694.2581s
	iters: 1000, epoch: 2 | loss: 0.2747122
	speed: 4.4250s/iter; left time: 38390.9039s
Epoch: 2 cost time: 4631.24715423584
Epoch: 2, Steps: 1075 | Train Loss: 0.2179007 Vali Loss: 0.1558466 Test Loss: 0.2354007
EarlyStopping counter: 1 out of 3
Updating learning rate to 0.0005
	iters: 100, epoch: 3 | loss: 0.2077543
	speed: 37.9991s/iter; left time: 323030.3486s
	iters: 200, epoch: 3 | loss: 0.1831462
	speed: 4.4514s/iter; left time: 37396.4580s
	iters: 300, epoch: 3 | loss: 0.2073178
	speed: 4.4354s/iter; left time: 36818.6244s
	iters: 400, epoch: 3 | loss: 0.1578790
	speed: 4.3729s/iter; left time: 35861.7629s
	iters: 500, epoch: 3 | loss: 0.2597316
	speed: 4.0404s/iter; left time: 32731.0114s
	iters: 600, epoch: 3 | loss: 0.2157905
	speed: 4.3887s/iter; left time: 35113.7976s
	iters: 700, epoch: 3 | loss: 0.3538859
	speed: 4.3274s/iter; left time: 34190.4507s
	iters: 800, epoch: 3 | loss: 0.1466536
	speed: 4.2653s/iter; left time: 33273.4789s
	iters: 900, epoch: 3 | loss: 0.1766819
	speed: 4.1650s/iter; left time: 32074.7803s
	iters: 1000, epoch: 3 | loss: 0.1236084
	speed: 4.3696s/iter; left time: 33213.0332s
Epoch: 3 cost time: 4614.033910989761
Epoch: 3, Steps: 1075 | Train Loss: 0.2058661 Vali Loss: 0.1688251 Test Loss: 0.2937625
EarlyStopping counter: 2 out of 3
Updating learning rate to 0.00025
	iters: 100, epoch: 4 | loss: 0.4486032
	speed: 37.9890s/iter; left time: 282106.1171s
	iters: 200, epoch: 4 | loss: 0.3413717
	speed: 4.0748s/iter; left time: 29851.8963s
	iters: 300, epoch: 4 | loss: 0.1833013
	speed: 4.2266s/iter; left time: 30541.5243s
	iters: 400, epoch: 4 | loss: 0.1817342
	speed: 4.3301s/iter; left time: 30856.0063s
	iters: 500, epoch: 4 | loss: 0.2411598
	speed: 4.3204s/iter; left time: 30355.4210s
	iters: 600, epoch: 4 | loss: 0.1756381
	speed: 4.0302s/iter; left time: 27913.4321s
	iters: 700, epoch: 4 | loss: 0.2123707
	speed: 4.2815s/iter; left time: 29225.2896s
	iters: 800, epoch: 4 | loss: 0.1604946
	speed: 4.2924s/iter; left time: 28870.7345s
	iters: 900, epoch: 4 | loss: 0.1178700
	speed: 4.3568s/iter; left time: 28867.8378s
	iters: 1000, epoch: 4 | loss: 0.1553111
	speed: 3.9975s/iter; left time: 26087.5312s
Epoch: 4 cost time: 4543.229023218155
Epoch: 4, Steps: 1075 | Train Loss: 0.1990680 Vali Loss: 0.1585100 Test Loss: 0.2685277
EarlyStopping counter: 3 out of 3
Early stopping
>>>>>>>testing : long_term_forecast_ETTm2_96_96_LDM4TS_ETTm2_ftM_sl96_ll48_pl96_dm128_fs1_2<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
test 11425
test shape: (11425, 96, 7) (11425, 96, 7)
test shape: (11425, 96, 7) (11425, 96, 7)
mse:0.25216054916381836, mae:0.3263589143753052, dtw:-999
True
Args in experiment:
[1mBasic Config[0m
  Task Name:          long_term_forecast  Is Training:        1                   
  Model ID:           ETTm2_192_192       Model:              LDM4TS              

[1mData Loader[0m
  Data:               ETTm2               Root Path:          ./dataset/ETT-small/
  Data Path:          ETTm2.csv           Features:           M                   
  Target:             OT                  Freq:               h                   
  Checkpoints:        ./checkpoints/      

[1mForecasting Task[0m
  Seq Len:            192                 Label Len:          48                  
  Pred Len:           192                 Seasonal Patterns:  Monthly             
  Inverse:            0                   

[1mModel Parameters[0m
  Top k:              5                   Num Kernels:        6                   
  Enc In:             7                   Dec In:             7                   
  C Out:              7                   d model:            128                 
  n heads:            8                   e layers:           2                   
  d layers:           1                   d FF:               768                 
  Moving Avg:         25                  Factor:             3                   
  Distil:             1                   Dropout:            0.1                 
  Embed:              timeF               Activation:         gelu                

[1mRun Parameters[0m
  Num Workers:        12                  Itr:                3                   
  Train Epochs:       10                  Batch Size:         32                  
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


Learnable model parameters: 4,951,589
Total model parameters: 307,569,932
>>>>>>>start training : long_term_forecast_ETTm2_192_192_LDM4TS_ETTm2_ftM_sl192_ll48_pl192_dm128_fs1_0>>>>>>>>>>>>>>>>>>>>>>>>>>
train 34177
val 11329
test 11329
	iters: 100, epoch: 1 | loss: 0.4839902
	speed: 7.7702s/iter; left time: 82293.7309s
	iters: 200, epoch: 1 | loss: 0.1948979
	speed: 8.0955s/iter; left time: 84929.6691s
	iters: 300, epoch: 1 | loss: 0.7491077
	speed: 7.7106s/iter; left time: 80120.7806s
	iters: 400, epoch: 1 | loss: 0.3039331
	speed: 8.0876s/iter; left time: 83229.4443s
	iters: 500, epoch: 1 | loss: 0.2411218
	speed: 3.8218s/iter; left time: 38948.0669s
	iters: 600, epoch: 1 | loss: 0.3568403
	speed: 1.1909s/iter; left time: 12017.4954s
	iters: 700, epoch: 1 | loss: 0.2672628
	speed: 1.1947s/iter; left time: 11936.0877s
	iters: 800, epoch: 1 | loss: 0.1797644
	speed: 1.2142s/iter; left time: 12009.5341s
	iters: 900, epoch: 1 | loss: 0.2257660
	speed: 1.1910s/iter; left time: 11660.6802s
	iters: 1000, epoch: 1 | loss: 0.1946008
	speed: 1.1940s/iter; left time: 11570.6888s
Epoch: 1 cost time: 4228.500424623489
Epoch: 1, Steps: 1069 | Train Loss: 0.3003510 Vali Loss: 0.1848892 Test Loss: 0.2861944
Validation loss decreased (inf --> 0.184889).  Saving model ...
The current model save path is: ./checkpoints/long_term_forecast_ETTm2_192_192_LDM4TS_ETTm2_ftM_sl192_ll48_pl192_dm128_fs1_0/checkpoint.pth
Updating learning rate to 0.001
	iters: 100, epoch: 2 | loss: 0.3992450
	speed: 10.6237s/iter; left time: 101159.2442s
	iters: 200, epoch: 2 | loss: 0.2452963
	speed: 1.1943s/iter; left time: 11253.1291s
	iters: 300, epoch: 2 | loss: 0.2257059
	speed: 1.1873s/iter; left time: 11067.5765s
	iters: 400, epoch: 2 | loss: 0.1616153
	speed: 1.1903s/iter; left time: 10977.3368s
	iters: 500, epoch: 2 | loss: 0.2633764
	speed: 1.1983s/iter; left time: 10931.0993s
	iters: 600, epoch: 2 | loss: 0.3264268
	speed: 1.1978s/iter; left time: 10806.8916s
	iters: 700, epoch: 2 | loss: 0.3969147
	speed: 1.1918s/iter; left time: 10633.3294s
	iters: 800, epoch: 2 | loss: 0.4434629
	speed: 1.2081s/iter; left time: 10657.8615s
	iters: 900, epoch: 2 | loss: 0.2852252
	speed: 1.1953s/iter; left time: 10425.3604s
	iters: 1000, epoch: 2 | loss: 0.1977392
	speed: 1.1910s/iter; left time: 10268.6596s
Epoch: 2 cost time: 1275.621007680893
Epoch: 2, Steps: 1069 | Train Loss: 0.2706614 Vali Loss: 0.2069367 Test Loss: 0.3954093
EarlyStopping counter: 1 out of 3
Updating learning rate to 0.0005
	iters: 100, epoch: 3 | loss: 0.2132643
	speed: 10.6305s/iter; left time: 89859.3880s
	iters: 200, epoch: 3 | loss: 0.1572904
	speed: 1.1910s/iter; left time: 9948.3756s
	iters: 300, epoch: 3 | loss: 0.2386335
	speed: 1.1862s/iter; left time: 9789.3766s
	iters: 400, epoch: 3 | loss: 0.1910220
	speed: 1.2083s/iter; left time: 9851.3524s
	iters: 500, epoch: 3 | loss: 0.2813327
	speed: 1.1946s/iter; left time: 9619.7653s
	iters: 600, epoch: 3 | loss: 0.1865773
	speed: 1.1935s/iter; left time: 9492.0314s
	iters: 700, epoch: 3 | loss: 0.3601280
	speed: 1.1978s/iter; left time: 9405.9847s
	iters: 800, epoch: 3 | loss: 0.2061652
	speed: 1.1948s/iter; left time: 9263.1941s
	iters: 900, epoch: 3 | loss: 0.3584793
	speed: 1.1944s/iter; left time: 9140.8521s
	iters: 1000, epoch: 3 | loss: 0.1549097
	speed: 1.1981s/iter; left time: 9049.5415s
Epoch: 3 cost time: 1277.4915239810944
Epoch: 3, Steps: 1069 | Train Loss: 0.2491718 Vali Loss: 0.2171860 Test Loss: 0.4562353
EarlyStopping counter: 2 out of 3
Updating learning rate to 0.00025
	iters: 100, epoch: 4 | loss: 0.3332828
	speed: 10.6555s/iter; left time: 78679.9742s
	iters: 200, epoch: 4 | loss: 0.2195626
	speed: 1.1981s/iter; left time: 8726.8131s
	iters: 300, epoch: 4 | loss: 0.2210763
	speed: 1.1973s/iter; left time: 8601.1653s
	iters: 400, epoch: 4 | loss: 0.3641002
	speed: 1.1979s/iter; left time: 8486.2713s
	iters: 500, epoch: 4 | loss: 0.3110366
	speed: 1.1974s/iter; left time: 8362.8776s
	iters: 600, epoch: 4 | loss: 0.2438426
	speed: 1.2019s/iter; left time: 8273.7429s
	iters: 700, epoch: 4 | loss: 0.1763419
	speed: 1.1924s/iter; left time: 8089.2169s
	iters: 800, epoch: 4 | loss: 0.2378514
	speed: 1.1982s/iter; left time: 8008.8033s
	iters: 900, epoch: 4 | loss: 0.2661582
	speed: 1.1989s/iter; left time: 7893.8318s
	iters: 1000, epoch: 4 | loss: 0.3445731
	speed: 1.1948s/iter; left time: 7747.1857s
Epoch: 4 cost time: 1280.6659739017487
Epoch: 4, Steps: 1069 | Train Loss: 0.2380272 Vali Loss: 0.2220218 Test Loss: 0.4887127
EarlyStopping counter: 3 out of 3
Early stopping
>>>>>>>testing : long_term_forecast_ETTm2_192_192_LDM4TS_ETTm2_ftM_sl192_ll48_pl192_dm128_fs1_0<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
test 11329
test shape: (11329, 192, 7) (11329, 192, 7)
test shape: (11329, 192, 7) (11329, 192, 7)
mse:0.2868281602859497, mae:0.34140563011169434, dtw:-999
Use GPU: cuda:0
dataset description: The Electricity Transformer Temperature (ETT) is a crucial indicator in the electric power long-term deployment. This dataset consists of 2 years data from two separated counties in China. To explore the granularity on the Long sequence time-series forecasting (LSTF) problem, different subsets are created, {ETTh1, ETTh2} for 1-hour-level and ETTm1 for 15-minutes-level. Each data point consists of the target value ”oil temperature” and 6 power load features. The train/val/test is 12/4/4 months.


Learnable model parameters: 4,951,589
Total model parameters: 307,569,932
>>>>>>>start training : long_term_forecast_ETTm2_192_192_LDM4TS_ETTm2_ftM_sl192_ll48_pl192_dm128_fs1_1>>>>>>>>>>>>>>>>>>>>>>>>>>
train 34177
val 11329
test 11329
	iters: 100, epoch: 1 | loss: 0.3198887
	speed: 1.1926s/iter; left time: 12630.9325s
	iters: 200, epoch: 1 | loss: 0.2178378
	speed: 1.1965s/iter; left time: 12552.2503s
	iters: 300, epoch: 1 | loss: 0.2465602
	speed: 1.1978s/iter; left time: 12446.4867s
	iters: 400, epoch: 1 | loss: 0.3301134
	speed: 1.1936s/iter; left time: 12282.8506s
	iters: 500, epoch: 1 | loss: 0.3342738
	speed: 1.1815s/iter; left time: 12040.5828s
	iters: 600, epoch: 1 | loss: 0.3296619
	speed: 1.1849s/iter; left time: 11956.9928s
	iters: 700, epoch: 1 | loss: 0.2784810
	speed: 1.1855s/iter; left time: 11844.0582s
	iters: 800, epoch: 1 | loss: 0.3386517
	speed: 1.1989s/iter; left time: 11858.4970s
	iters: 900, epoch: 1 | loss: 0.3722882
	speed: 1.1938s/iter; left time: 11688.0422s
	iters: 1000, epoch: 1 | loss: 0.2494140
	speed: 1.1865s/iter; left time: 11498.2154s
Epoch: 1 cost time: 1272.611858844757
Epoch: 1, Steps: 1069 | Train Loss: 0.3125695 Vali Loss: 0.2129825 Test Loss: 0.3188266
Validation loss decreased (inf --> 0.212983).  Saving model ...
The current model save path is: ./checkpoints/long_term_forecast_ETTm2_192_192_LDM4TS_ETTm2_ftM_sl192_ll48_pl192_dm128_fs1_1/checkpoint.pth
Updating learning rate to 0.001
	iters: 100, epoch: 2 | loss: 0.4100429
	speed: 10.7049s/iter; left time: 101932.5109s
	iters: 200, epoch: 2 | loss: 0.2634544
	speed: 1.1839s/iter; left time: 11154.7690s
	iters: 300, epoch: 2 | loss: 0.3186904
	speed: 1.1920s/iter; left time: 11111.6001s
	iters: 400, epoch: 2 | loss: 0.3597746
	speed: 1.1832s/iter; left time: 10911.2220s
	iters: 500, epoch: 2 | loss: 0.1829198
	speed: 1.1800s/iter; left time: 10763.7154s
	iters: 600, epoch: 2 | loss: 0.3592607
	speed: 1.1855s/iter; left time: 10695.9049s
	iters: 700, epoch: 2 | loss: 0.2684664
	speed: 1.1814s/iter; left time: 10540.2353s
	iters: 800, epoch: 2 | loss: 0.2622017
	speed: 1.1805s/iter; left time: 10414.6961s
	iters: 900, epoch: 2 | loss: 0.2885028
	speed: 1.1816s/iter; left time: 10306.0097s
	iters: 1000, epoch: 2 | loss: 0.3033452
	speed: 1.1974s/iter; left time: 10324.2848s
Epoch: 2 cost time: 1267.9020075798035
Epoch: 2, Steps: 1069 | Train Loss: 0.2829513 Vali Loss: 0.2086409 Test Loss: 0.3620525
Validation loss decreased (0.212983 --> 0.208641).  Saving model ...
The current model save path is: ./checkpoints/long_term_forecast_ETTm2_192_192_LDM4TS_ETTm2_ftM_sl192_ll48_pl192_dm128_fs1_1/checkpoint.pth
Updating learning rate to 0.0005
	iters: 100, epoch: 3 | loss: 0.2697456
	speed: 10.6588s/iter; left time: 90098.9259s
	iters: 200, epoch: 3 | loss: 0.2402207
	speed: 1.1837s/iter; left time: 9887.2548s
	iters: 300, epoch: 3 | loss: 0.2713297
	speed: 1.1828s/iter; left time: 9761.8685s
	iters: 400, epoch: 3 | loss: 0.2092037
	speed: 1.1948s/iter; left time: 9741.5857s
	iters: 500, epoch: 3 | loss: 0.1751589
	speed: 1.1880s/iter; left time: 9567.1383s
	iters: 600, epoch: 3 | loss: 0.1503843
	speed: 1.1893s/iter; left time: 9458.4954s
	iters: 700, epoch: 3 | loss: 0.3970520
	speed: 1.1916s/iter; left time: 9357.3317s
	iters: 800, epoch: 3 | loss: 0.3196313
	speed: 1.1944s/iter; left time: 9260.4432s
	iters: 900, epoch: 3 | loss: 0.2367204
	speed: 1.1882s/iter; left time: 9092.9772s
	iters: 1000, epoch: 3 | loss: 0.2369289
	speed: 1.1797s/iter; left time: 8910.4982s
Epoch: 3 cost time: 1270.0311255455017
Epoch: 3, Steps: 1069 | Train Loss: 0.2625775 Vali Loss: 0.2372397 Test Loss: 0.4902611
EarlyStopping counter: 1 out of 3
Updating learning rate to 0.00025
	iters: 100, epoch: 4 | loss: 0.2934106
	speed: 10.6618s/iter; left time: 78726.5494s
	iters: 200, epoch: 4 | loss: 0.1762384
	speed: 1.1859s/iter; left time: 8637.8620s
	iters: 300, epoch: 4 | loss: 0.2665372
	speed: 1.1895s/iter; left time: 8545.3890s
	iters: 400, epoch: 4 | loss: 0.3059219
	speed: 1.1816s/iter; left time: 8370.3473s
	iters: 500, epoch: 4 | loss: 0.1381368
	speed: 1.1978s/iter; left time: 8365.1474s
	iters: 600, epoch: 4 | loss: 0.4034353
	speed: 1.1841s/iter; left time: 8151.4865s
	iters: 700, epoch: 4 | loss: 0.1402791
	speed: 1.1916s/iter; left time: 8083.6687s
	iters: 800, epoch: 4 | loss: 0.2043672
	speed: 1.1909s/iter; left time: 7959.8585s
	iters: 900, epoch: 4 | loss: 0.2032075
	speed: 1.1901s/iter; left time: 7835.5226s
	iters: 1000, epoch: 4 | loss: 0.2606083
	speed: 1.1863s/iter; left time: 7691.8424s
Epoch: 4 cost time: 1269.2416360378265
Epoch: 4, Steps: 1069 | Train Loss: 0.2498288 Vali Loss: 0.2160549 Test Loss: 0.4376507
EarlyStopping counter: 2 out of 3
Updating learning rate to 0.000125
	iters: 100, epoch: 5 | loss: 0.1792155
	speed: 10.6640s/iter; left time: 67343.4105s
	iters: 200, epoch: 5 | loss: 0.3249925
	speed: 1.2234s/iter; left time: 7603.3430s
	iters: 300, epoch: 5 | loss: 0.1870449
	speed: 1.2061s/iter; left time: 7375.2598s
	iters: 400, epoch: 5 | loss: 0.1532101
	speed: 1.1915s/iter; left time: 7166.6272s
	iters: 500, epoch: 5 | loss: 0.3522258
	speed: 1.2102s/iter; left time: 7158.1369s
	iters: 600, epoch: 5 | loss: 0.1712516
	speed: 1.2003s/iter; left time: 6980.0125s
	iters: 700, epoch: 5 | loss: 0.2170130
	speed: 1.2030s/iter; left time: 6874.8863s
	iters: 800, epoch: 5 | loss: 0.2370089
	speed: 1.1949s/iter; left time: 6709.2200s
	iters: 900, epoch: 5 | loss: 0.2083893
	speed: 1.2034s/iter; left time: 6636.5494s
	iters: 1000, epoch: 5 | loss: 0.2641546
	speed: 1.1999s/iter; left time: 6497.2760s
Epoch: 5 cost time: 1286.2740125656128
Epoch: 5, Steps: 1069 | Train Loss: 0.2433426 Vali Loss: 0.2306157 Test Loss: 0.4799864
EarlyStopping counter: 3 out of 3
Early stopping
>>>>>>>testing : long_term_forecast_ETTm2_192_192_LDM4TS_ETTm2_ftM_sl192_ll48_pl192_dm128_fs1_1<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
test 11329
test shape: (11329, 192, 7) (11329, 192, 7)
test shape: (11329, 192, 7) (11329, 192, 7)
mse:0.36266666650772095, mae:0.38629522919654846, dtw:-999
Use GPU: cuda:0
dataset description: The Electricity Transformer Temperature (ETT) is a crucial indicator in the electric power long-term deployment. This dataset consists of 2 years data from two separated counties in China. To explore the granularity on the Long sequence time-series forecasting (LSTF) problem, different subsets are created, {ETTh1, ETTh2} for 1-hour-level and ETTm1 for 15-minutes-level. Each data point consists of the target value ”oil temperature” and 6 power load features. The train/val/test is 12/4/4 months.


Learnable model parameters: 4,951,589
Total model parameters: 307,569,932
>>>>>>>start training : long_term_forecast_ETTm2_192_192_LDM4TS_ETTm2_ftM_sl192_ll48_pl192_dm128_fs1_2>>>>>>>>>>>>>>>>>>>>>>>>>>
train 34177
val 11329
test 11329
	iters: 100, epoch: 1 | loss: 0.2850819
	speed: 1.1971s/iter; left time: 12678.9453s
	iters: 200, epoch: 1 | loss: 0.1645254
	speed: 1.2017s/iter; left time: 12606.8641s
	iters: 300, epoch: 1 | loss: 0.2529241
	speed: 1.2038s/iter; left time: 12508.3513s
	iters: 400, epoch: 1 | loss: 0.2755319
	speed: 1.1926s/iter; left time: 12272.6367s
	iters: 500, epoch: 1 | loss: 0.2926126
	speed: 1.1985s/iter; left time: 12214.1981s
	iters: 600, epoch: 1 | loss: 0.2832870
	speed: 1.1861s/iter; left time: 11969.0494s
	iters: 700, epoch: 1 | loss: 0.3955168
	speed: 1.1989s/iter; left time: 11978.3309s
	iters: 800, epoch: 1 | loss: 0.4908007
	speed: 1.1827s/iter; left time: 11698.1601s
	iters: 900, epoch: 1 | loss: 0.1624888
	speed: 1.1892s/iter; left time: 11643.7674s
	iters: 1000, epoch: 1 | loss: 0.1272348
	speed: 1.1929s/iter; left time: 11560.7566s
Epoch: 1 cost time: 1276.2503192424774
Epoch: 1, Steps: 1069 | Train Loss: 0.3040711 Vali Loss: 0.1870964 Test Loss: 0.2787657
Validation loss decreased (inf --> 0.187096).  Saving model ...
The current model save path is: ./checkpoints/long_term_forecast_ETTm2_192_192_LDM4TS_ETTm2_ftM_sl192_ll48_pl192_dm128_fs1_2/checkpoint.pth
Updating learning rate to 0.001
	iters: 100, epoch: 2 | loss: 0.2271862
	speed: 10.7561s/iter; left time: 102419.7727s
	iters: 200, epoch: 2 | loss: 0.3183612
	speed: 1.1929s/iter; left time: 11239.6899s
	iters: 300, epoch: 2 | loss: 0.3164584
	speed: 1.1887s/iter; left time: 11081.2055s
	iters: 400, epoch: 2 | loss: 0.1592886
	speed: 1.1925s/iter; left time: 10997.5435s
	iters: 500, epoch: 2 | loss: 0.1723936
	speed: 1.2084s/iter; left time: 11022.9618s
	iters: 600, epoch: 2 | loss: 0.2635657
	speed: 1.1977s/iter; left time: 10805.5296s
	iters: 700, epoch: 2 | loss: 0.2082901
	speed: 1.1898s/iter; left time: 10615.3917s
	iters: 800, epoch: 2 | loss: 0.1424545
	speed: 1.1931s/iter; left time: 10525.6830s
	iters: 900, epoch: 2 | loss: 0.2015638
	speed: 1.1977s/iter; left time: 10446.4367s
	iters: 1000, epoch: 2 | loss: 0.5196025
	speed: 1.1917s/iter; left time: 10275.0434s
Epoch: 2 cost time: 1275.408759355545
Epoch: 2, Steps: 1069 | Train Loss: 0.2816768 Vali Loss: 0.1936186 Test Loss: 0.3151576
EarlyStopping counter: 1 out of 3
Updating learning rate to 0.0005
	iters: 100, epoch: 3 | loss: 0.2100823
	speed: 10.7039s/iter; left time: 90479.6948s
	iters: 200, epoch: 3 | loss: 0.1938914
	speed: 1.2040s/iter; left time: 10057.2603s
	iters: 300, epoch: 3 | loss: 0.1728360
	speed: 1.2085s/iter; left time: 9974.1100s
	iters: 400, epoch: 3 | loss: 0.4145491
	speed: 1.1896s/iter; left time: 9698.9255s
	iters: 500, epoch: 3 | loss: 0.3296981
	speed: 1.1969s/iter; left time: 9638.6559s
	iters: 600, epoch: 3 | loss: 0.2216387
	speed: 1.2008s/iter; left time: 9550.2759s
	iters: 700, epoch: 3 | loss: 0.2176861
	speed: 1.1945s/iter; left time: 9380.4557s
	iters: 800, epoch: 3 | loss: 0.1393983
	speed: 1.1969s/iter; left time: 9279.7098s
	iters: 900, epoch: 3 | loss: 0.1472583
	speed: 1.1938s/iter; left time: 9136.3083s
	iters: 1000, epoch: 3 | loss: 0.2202915
	speed: 1.1933s/iter; left time: 9013.1599s
Epoch: 3 cost time: 1280.5412166118622
Epoch: 3, Steps: 1069 | Train Loss: 0.2563712 Vali Loss: 0.2341381 Test Loss: 0.4893521
EarlyStopping counter: 2 out of 3
Updating learning rate to 0.00025
	iters: 100, epoch: 4 | loss: 0.3780154
	speed: 10.7352s/iter; left time: 79268.9052s
	iters: 200, epoch: 4 | loss: 0.2544128
	speed: 1.2020s/iter; left time: 8755.2908s
	iters: 300, epoch: 4 | loss: 0.3147065
	speed: 1.1998s/iter; left time: 8619.2417s
	iters: 400, epoch: 4 | loss: 0.1676653
	speed: 1.1996s/iter; left time: 8498.0017s
	iters: 500, epoch: 4 | loss: 0.1832325
	speed: 1.2031s/iter; left time: 8402.1291s
	iters: 600, epoch: 4 | loss: 0.2119729
	speed: 1.1998s/iter; left time: 8259.4397s
	iters: 700, epoch: 4 | loss: 0.2569973
	speed: 1.1975s/iter; left time: 8123.9795s
	iters: 800, epoch: 4 | loss: 0.2837940
	speed: 1.2005s/iter; left time: 8024.4670s
	iters: 900, epoch: 4 | loss: 0.1990470
	speed: 1.2061s/iter; left time: 7940.8232s
	iters: 1000, epoch: 4 | loss: 0.2400210
	speed: 1.1972s/iter; left time: 7762.3912s
Epoch: 4 cost time: 1283.1057295799255
Epoch: 4, Steps: 1069 | Train Loss: 0.2449160 Vali Loss: 0.2331106 Test Loss: 0.5051812
EarlyStopping counter: 3 out of 3
Early stopping
>>>>>>>testing : long_term_forecast_ETTm2_192_192_LDM4TS_ETTm2_ftM_sl192_ll48_pl192_dm128_fs1_2<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
test 11329
test shape: (11329, 192, 7) (11329, 192, 7)
test shape: (11329, 192, 7) (11329, 192, 7)
mse:0.279269278049469, mae:0.33831480145454407, dtw:-999
True
Args in experiment:
[1mBasic Config[0m
  Task Name:          long_term_forecast  Is Training:        1                   
  Model ID:           ETTm2_336_336       Model:              LDM4TS              

[1mData Loader[0m
  Data:               ETTm2               Root Path:          ./dataset/ETT-small/
  Data Path:          ETTm2.csv           Features:           M                   
  Target:             OT                  Freq:               h                   
  Checkpoints:        ./checkpoints/      

[1mForecasting Task[0m
  Seq Len:            336                 Label Len:          48                  
  Pred Len:           336                 Seasonal Patterns:  Monthly             
  Inverse:            0                   

[1mModel Parameters[0m
  Top k:              5                   Num Kernels:        6                   
  Enc In:             7                   Dec In:             7                   
  C Out:              7                   d model:            128                 
  n heads:            8                   e layers:           2                   
  d layers:           1                   d FF:               768                 
  Moving Avg:         25                  Factor:             3                   
  Distil:             1                   Dropout:            0.1                 
  Embed:              timeF               Activation:         gelu                

[1mRun Parameters[0m
  Num Workers:        12                  Itr:                3                   
  Train Epochs:       10                  Batch Size:         32                  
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


Learnable model parameters: 6,430,613
Total model parameters: 309,048,956
>>>>>>>start training : long_term_forecast_ETTm2_336_336_LDM4TS_ETTm2_ftM_sl336_ll48_pl336_dm128_fs1_0>>>>>>>>>>>>>>>>>>>>>>>>>>
train 33889
val 11185
test 11185
	iters: 100, epoch: 1 | loss: 0.1942626
	speed: 1.9389s/iter; left time: 20360.1129s
	iters: 200, epoch: 1 | loss: 0.2131629
	speed: 1.9275s/iter; left time: 20047.7779s
	iters: 300, epoch: 1 | loss: 0.3124476
	speed: 1.9055s/iter; left time: 19628.1380s
	iters: 400, epoch: 1 | loss: 0.3305426
	speed: 1.9248s/iter; left time: 19634.5414s
	iters: 500, epoch: 1 | loss: 0.4952461
	speed: 1.9144s/iter; left time: 19337.3671s
	iters: 600, epoch: 1 | loss: 0.2353241
	speed: 1.9048s/iter; left time: 19049.5465s
	iters: 700, epoch: 1 | loss: 0.3082689
	speed: 1.9204s/iter; left time: 19013.6212s
	iters: 800, epoch: 1 | loss: 0.3804905
	speed: 1.9103s/iter; left time: 18722.5991s
	iters: 900, epoch: 1 | loss: 0.3635963
	speed: 1.9188s/iter; left time: 18614.7113s
	iters: 1000, epoch: 1 | loss: 0.3282533
	speed: 1.9026s/iter; left time: 18267.0079s
Epoch: 1 cost time: 2029.5260524749756
Epoch: 1, Steps: 1060 | Train Loss: 0.3487075 Vali Loss: 0.3401983 Test Loss: 0.7985327
Validation loss decreased (inf --> 0.340198).  Saving model ...
The current model save path is: ./checkpoints/long_term_forecast_ETTm2_336_336_LDM4TS_ETTm2_ftM_sl336_ll48_pl336_dm128_fs1_0/checkpoint.pth
Updating learning rate to 0.001
	iters: 100, epoch: 2 | loss: 0.3388589
	speed: 16.4677s/iter; left time: 155471.3194s
	iters: 200, epoch: 2 | loss: 0.3777179
	speed: 1.9064s/iter; left time: 17808.0425s
	iters: 300, epoch: 2 | loss: 0.2948715
	speed: 1.8918s/iter; left time: 17481.8580s
	iters: 400, epoch: 2 | loss: 0.2420638
	speed: 1.8786s/iter; left time: 17172.6921s
	iters: 500, epoch: 2 | loss: 0.2210924
	speed: 1.9051s/iter; left time: 17223.7305s
	iters: 600, epoch: 2 | loss: 0.3662461
	speed: 1.9057s/iter; left time: 17038.8980s
	iters: 700, epoch: 2 | loss: 0.2110592
	speed: 1.8915s/iter; left time: 16722.8431s
	iters: 800, epoch: 2 | loss: 0.2764424
	speed: 1.8952s/iter; left time: 16565.7895s
	iters: 900, epoch: 2 | loss: 0.2475250
	speed: 1.8920s/iter; left time: 16348.3455s
	iters: 1000, epoch: 2 | loss: 0.2557679
	speed: 1.8945s/iter; left time: 16180.8680s
Epoch: 2 cost time: 2007.6728601455688
Epoch: 2, Steps: 1060 | Train Loss: 0.3001874 Vali Loss: 0.3090931 Test Loss: 0.6182619
Validation loss decreased (0.340198 --> 0.309093).  Saving model ...
The current model save path is: ./checkpoints/long_term_forecast_ETTm2_336_336_LDM4TS_ETTm2_ftM_sl336_ll48_pl336_dm128_fs1_0/checkpoint.pth
Updating learning rate to 0.0005
	iters: 100, epoch: 3 | loss: 0.3322179
	speed: 16.4274s/iter; left time: 137678.0171s
	iters: 200, epoch: 3 | loss: 0.2711337
	speed: 1.8858s/iter; left time: 15615.9022s
	iters: 300, epoch: 3 | loss: 0.2160909
	speed: 1.9029s/iter; left time: 15567.7470s
	iters: 400, epoch: 3 | loss: 0.2838549
	speed: 1.8999s/iter; left time: 15353.3926s
	iters: 500, epoch: 3 | loss: 0.2350999
	speed: 1.9007s/iter; left time: 15169.5380s
	iters: 600, epoch: 3 | loss: 0.2593207
	speed: 1.8936s/iter; left time: 14923.5291s
	iters: 700, epoch: 3 | loss: 0.2324556
	speed: 1.8855s/iter; left time: 14670.9997s
	iters: 800, epoch: 3 | loss: 0.2644227
	speed: 1.8866s/iter; left time: 14490.8824s
	iters: 900, epoch: 3 | loss: 0.2827394
	speed: 1.9227s/iter; left time: 14576.1072s
	iters: 1000, epoch: 3 | loss: 0.2922032
	speed: 1.8973s/iter; left time: 14193.4415s
Epoch: 3 cost time: 2010.9749813079834
Epoch: 3, Steps: 1060 | Train Loss: 0.2594978 Vali Loss: 0.3154392 Test Loss: 0.6826142
EarlyStopping counter: 1 out of 3
Updating learning rate to 0.00025
	iters: 100, epoch: 4 | loss: 0.1395556
	speed: 16.4537s/iter; left time: 120457.7286s
	iters: 200, epoch: 4 | loss: 0.2509832
	speed: 1.9108s/iter; left time: 13798.2340s
	iters: 300, epoch: 4 | loss: 0.2862758
	speed: 1.9090s/iter; left time: 13594.1415s
	iters: 400, epoch: 4 | loss: 0.2682167
	speed: 1.8895s/iter; left time: 13266.4796s
	iters: 500, epoch: 4 | loss: 0.1763922
	speed: 1.8989s/iter; left time: 13142.1340s
	iters: 600, epoch: 4 | loss: 0.2843623
	speed: 1.8948s/iter; left time: 12924.7471s
	iters: 700, epoch: 4 | loss: 0.2440300
	speed: 1.9001s/iter; left time: 12770.8378s
	iters: 800, epoch: 4 | loss: 0.1574426
	speed: 1.8846s/iter; left time: 12477.7847s
	iters: 900, epoch: 4 | loss: 0.2993372
	speed: 1.9143s/iter; left time: 12483.3616s
	iters: 1000, epoch: 4 | loss: 0.2276414
	speed: 1.9130s/iter; left time: 12283.4282s
Epoch: 4 cost time: 2013.7272040843964
Epoch: 4, Steps: 1060 | Train Loss: 0.2317230 Vali Loss: 0.3196035 Test Loss: 0.7232155
EarlyStopping counter: 2 out of 3
Updating learning rate to 0.000125
	iters: 100, epoch: 5 | loss: 0.3177009
	speed: 16.3268s/iter; left time: 102221.9385s
	iters: 200, epoch: 5 | loss: 0.2313770
	speed: 1.9155s/iter; left time: 11801.6250s
	iters: 300, epoch: 5 | loss: 0.2088673
	speed: 1.9006s/iter; left time: 11519.5996s
	iters: 400, epoch: 5 | loss: 0.1489828
	speed: 1.9040s/iter; left time: 11349.6145s
	iters: 500, epoch: 5 | loss: 0.1708144
	speed: 1.9083s/iter; left time: 11184.4435s
	iters: 600, epoch: 5 | loss: 0.2859349
	speed: 1.9032s/iter; left time: 10964.4975s
	iters: 700, epoch: 5 | loss: 0.2788627
	speed: 1.9173s/iter; left time: 10853.6954s
	iters: 800, epoch: 5 | loss: 0.3001619
	speed: 1.9018s/iter; left time: 10575.7414s
	iters: 900, epoch: 5 | loss: 0.2461166
	speed: 1.9149s/iter; left time: 10457.0622s
	iters: 1000, epoch: 5 | loss: 0.1975674
	speed: 1.9082s/iter; left time: 10229.8538s
Epoch: 5 cost time: 2020.2880430221558
Epoch: 5, Steps: 1060 | Train Loss: 0.2170089 Vali Loss: 0.3204207 Test Loss: 0.6635979
EarlyStopping counter: 3 out of 3
Early stopping
>>>>>>>testing : long_term_forecast_ETTm2_336_336_LDM4TS_ETTm2_ftM_sl336_ll48_pl336_dm128_fs1_0<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
test 11185
test shape: (11185, 336, 7) (11185, 336, 7)
test shape: (11185, 336, 7) (11185, 336, 7)
mse:0.6181738972663879, mae:0.5152757167816162, dtw:-999
Use GPU: cuda:0
dataset description: The Electricity Transformer Temperature (ETT) is a crucial indicator in the electric power long-term deployment. This dataset consists of 2 years data from two separated counties in China. To explore the granularity on the Long sequence time-series forecasting (LSTF) problem, different subsets are created, {ETTh1, ETTh2} for 1-hour-level and ETTm1 for 15-minutes-level. Each data point consists of the target value ”oil temperature” and 6 power load features. The train/val/test is 12/4/4 months.


Learnable model parameters: 6,430,613
Total model parameters: 309,048,956
>>>>>>>start training : long_term_forecast_ETTm2_336_336_LDM4TS_ETTm2_ftM_sl336_ll48_pl336_dm128_fs1_1>>>>>>>>>>>>>>>>>>>>>>>>>>
train 33889
val 11185
test 11185
	iters: 100, epoch: 1 | loss: 0.6107584
	speed: 1.9037s/iter; left time: 19991.0829s
	iters: 200, epoch: 1 | loss: 0.2199029
	speed: 1.8814s/iter; left time: 19568.1522s
	iters: 300, epoch: 1 | loss: 0.4164236
	speed: 1.8801s/iter; left time: 19367.2065s
	iters: 400, epoch: 1 | loss: 0.3632550
	speed: 1.8956s/iter; left time: 19337.1068s
	iters: 500, epoch: 1 | loss: 0.2587161
	speed: 1.8877s/iter; left time: 19067.3280s
	iters: 600, epoch: 1 | loss: 0.3497830
	speed: 1.8868s/iter; left time: 18869.9724s
	iters: 700, epoch: 1 | loss: 0.3866027
	speed: 1.9102s/iter; left time: 18912.4545s
	iters: 800, epoch: 1 | loss: 0.2103066
	speed: 1.9002s/iter; left time: 18624.1257s
	iters: 900, epoch: 1 | loss: 0.3072061
	speed: 1.8788s/iter; left time: 18226.5424s
	iters: 1000, epoch: 1 | loss: 0.3028572
	speed: 1.8808s/iter; left time: 18057.4004s
Epoch: 1 cost time: 2002.7028410434723
Epoch: 1, Steps: 1060 | Train Loss: 0.3427944 Vali Loss: 0.3148339 Test Loss: 0.6720449
Validation loss decreased (inf --> 0.314834).  Saving model ...
The current model save path is: ./checkpoints/long_term_forecast_ETTm2_336_336_LDM4TS_ETTm2_ftM_sl336_ll48_pl336_dm128_fs1_1/checkpoint.pth
Updating learning rate to 0.001
	iters: 100, epoch: 2 | loss: 0.1842984
	speed: 16.4615s/iter; left time: 155412.9170s
	iters: 200, epoch: 2 | loss: 0.2251116
	speed: 1.8937s/iter; left time: 17688.5946s
	iters: 300, epoch: 2 | loss: 0.3862930
	speed: 1.8923s/iter; left time: 17486.3108s
	iters: 400, epoch: 2 | loss: 0.1953511
	speed: 1.8958s/iter; left time: 17329.6980s
