nohup: ignoring input
True
Args in experiment:
[1mBasic Config[0m
  Task Name:          long_term_forecast  Is Training:        1                   
  Model ID:           ETTm1_96_96         Model:              LDM4TS              

[1mData Loader[0m
  Data:               ETTm1               Root Path:          ./dataset/ETT-small/
  Data Path:          ETTm1.csv           Features:           M                   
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
>>>>>>>start training : long_term_forecast_ETTm1_96_96_LDM4TS_ETTm1_ftM_sl96_ll48_pl96_dm128_fs1_0>>>>>>>>>>>>>>>>>>>>>>>>>>
train 34369
val 11425
test 11425
	iters: 100, epoch: 1 | loss: 0.3307612
	speed: 0.7314s/iter; left time: 7790.5281s
	iters: 200, epoch: 1 | loss: 0.3435758
	speed: 0.7053s/iter; left time: 7442.0541s
	iters: 300, epoch: 1 | loss: 0.3343986
	speed: 0.7065s/iter; left time: 7383.2301s
	iters: 400, epoch: 1 | loss: 0.3622470
	speed: 0.7027s/iter; left time: 7273.4005s
	iters: 500, epoch: 1 | loss: 0.3518833
	speed: 0.7071s/iter; left time: 7248.9597s
	iters: 600, epoch: 1 | loss: 0.2789027
	speed: 0.7067s/iter; left time: 7173.9694s
	iters: 700, epoch: 1 | loss: 0.2865354
	speed: 0.7054s/iter; left time: 7090.0054s
	iters: 800, epoch: 1 | loss: 0.3152163
	speed: 0.7081s/iter; left time: 7046.6723s
	iters: 900, epoch: 1 | loss: 0.2901348
	speed: 0.7043s/iter; left time: 6937.7725s
	iters: 1000, epoch: 1 | loss: 0.2512948
	speed: 0.7062s/iter; left time: 6886.3203s
Epoch: 1 cost time: 760.3408939838409
Epoch: 1, Steps: 1075 | Train Loss: 0.3104115 Vali Loss: 0.4144561 Test Loss: 0.3454151
Validation loss decreased (inf --> 0.414456).  Saving model ...
The current model save path is: ./checkpoints/long_term_forecast_ETTm1_96_96_LDM4TS_ETTm1_ftM_sl96_ll48_pl96_dm128_fs1_0/checkpoint.pth
Updating learning rate to 0.001
	iters: 100, epoch: 2 | loss: 0.2527725
	speed: 6.4393s/iter; left time: 61663.0171s
	iters: 200, epoch: 2 | loss: 0.2663922
	speed: 0.7030s/iter; left time: 6661.7294s
	iters: 300, epoch: 2 | loss: 0.3211513
	speed: 0.7003s/iter; left time: 6566.3957s
	iters: 400, epoch: 2 | loss: 0.3253567
	speed: 0.7029s/iter; left time: 6520.2773s
	iters: 500, epoch: 2 | loss: 0.3383352
	speed: 0.7018s/iter; left time: 6439.5547s
	iters: 600, epoch: 2 | loss: 0.2348729
	speed: 0.7032s/iter; left time: 6382.1223s
	iters: 700, epoch: 2 | loss: 0.3000074
	speed: 0.7019s/iter; left time: 6300.5445s
	iters: 800, epoch: 2 | loss: 0.3218509
	speed: 0.7044s/iter; left time: 6252.6493s
	iters: 900, epoch: 2 | loss: 0.2847370
	speed: 0.6989s/iter; left time: 6133.5949s
	iters: 1000, epoch: 2 | loss: 0.3367745
	speed: 0.7063s/iter; left time: 6128.2341s
Epoch: 2 cost time: 755.4962785243988
Epoch: 2, Steps: 1075 | Train Loss: 0.2783759 Vali Loss: 0.4213116 Test Loss: 0.3969811
EarlyStopping counter: 1 out of 3
Updating learning rate to 0.0005
	iters: 100, epoch: 3 | loss: 0.2753402
	speed: 6.4513s/iter; left time: 54842.2166s
	iters: 200, epoch: 3 | loss: 0.2511057
	speed: 0.7006s/iter; left time: 5885.8522s
	iters: 300, epoch: 3 | loss: 0.3244980
	speed: 0.7011s/iter; left time: 5819.8091s
	iters: 400, epoch: 3 | loss: 0.2480563
	speed: 0.7024s/iter; left time: 5760.2661s
	iters: 500, epoch: 3 | loss: 0.2424143
	speed: 0.7067s/iter; left time: 5724.9290s
	iters: 600, epoch: 3 | loss: 0.2636817
	speed: 0.7034s/iter; left time: 5628.0651s
	iters: 700, epoch: 3 | loss: 0.2423908
	speed: 0.7003s/iter; left time: 5532.7758s
	iters: 800, epoch: 3 | loss: 0.2999848
	speed: 0.7021s/iter; left time: 5477.1906s
	iters: 900, epoch: 3 | loss: 0.2127035
	speed: 0.7013s/iter; left time: 5400.9649s
	iters: 1000, epoch: 3 | loss: 0.2143876
	speed: 0.7026s/iter; left time: 5340.2290s
Epoch: 3 cost time: 755.4141993522644
Epoch: 3, Steps: 1075 | Train Loss: 0.2562273 Vali Loss: 0.4392558 Test Loss: 0.3487252
EarlyStopping counter: 2 out of 3
Updating learning rate to 0.00025
	iters: 100, epoch: 4 | loss: 0.2393020
	speed: 6.4316s/iter; left time: 47760.8469s
	iters: 200, epoch: 4 | loss: 0.2551757
	speed: 0.7013s/iter; left time: 5137.8893s
	iters: 300, epoch: 4 | loss: 0.2438841
	speed: 0.6949s/iter; left time: 5021.1916s
	iters: 400, epoch: 4 | loss: 0.2845308
	speed: 0.6972s/iter; left time: 4968.2694s
	iters: 500, epoch: 4 | loss: 0.1977435
	speed: 0.6973s/iter; left time: 4899.3758s
	iters: 600, epoch: 4 | loss: 0.2527467
	speed: 0.7008s/iter; left time: 4854.0404s
	iters: 700, epoch: 4 | loss: 0.2571428
	speed: 0.6983s/iter; left time: 4766.5193s
	iters: 800, epoch: 4 | loss: 0.2540673
	speed: 0.6961s/iter; left time: 4681.9923s
	iters: 900, epoch: 4 | loss: 0.2369724
	speed: 0.6978s/iter; left time: 4623.7248s
	iters: 1000, epoch: 4 | loss: 0.2926917
	speed: 0.6964s/iter; left time: 4544.6621s
Epoch: 4 cost time: 750.4421446323395
Epoch: 4, Steps: 1075 | Train Loss: 0.2410083 Vali Loss: 0.4617304 Test Loss: 0.3721300
EarlyStopping counter: 3 out of 3
Early stopping
>>>>>>>testing : long_term_forecast_ETTm1_96_96_LDM4TS_ETTm1_ftM_sl96_ll48_pl96_dm128_fs1_0<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
test 11425
test shape: (11425, 96, 7) (11425, 96, 7)
test shape: (11425, 96, 7) (11425, 96, 7)
mse:0.34602656960487366, mae:0.3782504200935364, dtw:-999
Use GPU: cuda:0
dataset description: The Electricity Transformer Temperature (ETT) is a crucial indicator in the electric power long-term deployment. This dataset consists of 2 years data from two separated counties in China. To explore the granularity on the Long sequence time-series forecasting (LSTF) problem, different subsets are created, {ETTh1, ETTh2} for 1-hour-level and ETTm1 for 15-minutes-level. Each data point consists of the target value ”oil temperature” and 6 power load features. The train/val/test is 12/4/4 months.


Learnable model parameters: 4,334,213
Total model parameters: 306,952,556
>>>>>>>start training : long_term_forecast_ETTm1_96_96_LDM4TS_ETTm1_ftM_sl96_ll48_pl96_dm128_fs1_1>>>>>>>>>>>>>>>>>>>>>>>>>>
train 34369
val 11425
test 11425
	iters: 100, epoch: 1 | loss: 0.3421008
	speed: 0.7133s/iter; left time: 7597.1140s
	iters: 200, epoch: 1 | loss: 0.3258308
	speed: 0.7012s/iter; left time: 7397.8412s
	iters: 300, epoch: 1 | loss: 0.3326153
	speed: 0.7005s/iter; left time: 7321.2115s
	iters: 400, epoch: 1 | loss: 0.3496271
	speed: 0.7060s/iter; left time: 7308.0749s
	iters: 500, epoch: 1 | loss: 0.2951759
	speed: 0.7038s/iter; left time: 7214.2199s
	iters: 600, epoch: 1 | loss: 0.3315490
	speed: 0.7036s/iter; left time: 7142.1757s
	iters: 700, epoch: 1 | loss: 0.3255734
	speed: 0.7059s/iter; left time: 7094.9834s
	iters: 800, epoch: 1 | loss: 0.3328870
	speed: 0.7062s/iter; left time: 7027.0604s
	iters: 900, epoch: 1 | loss: 0.2913067
	speed: 0.7057s/iter; left time: 6951.3839s
	iters: 1000, epoch: 1 | loss: 0.3076796
	speed: 0.7050s/iter; left time: 6874.9034s
Epoch: 1 cost time: 757.3139827251434
Epoch: 1, Steps: 1075 | Train Loss: 0.3123114 Vali Loss: 0.4460071 Test Loss: 0.3756957
Validation loss decreased (inf --> 0.446007).  Saving model ...
The current model save path is: ./checkpoints/long_term_forecast_ETTm1_96_96_LDM4TS_ETTm1_ftM_sl96_ll48_pl96_dm128_fs1_1/checkpoint.pth
Updating learning rate to 0.001
	iters: 100, epoch: 2 | loss: 0.2645368
	speed: 6.4326s/iter; left time: 61598.8739s
	iters: 200, epoch: 2 | loss: 0.2608722
	speed: 0.7048s/iter; left time: 6679.1329s
	iters: 300, epoch: 2 | loss: 0.3225882
	speed: 0.7014s/iter; left time: 6576.5646s
	iters: 400, epoch: 2 | loss: 0.2678784
	speed: 0.7020s/iter; left time: 6511.7540s
	iters: 500, epoch: 2 | loss: 0.2779339
	speed: 0.6957s/iter; left time: 6384.0884s
	iters: 600, epoch: 2 | loss: 0.2718461
	speed: 0.6754s/iter; left time: 6129.8732s
	iters: 700, epoch: 2 | loss: 0.2543561
	speed: 0.6774s/iter; left time: 6080.5260s
	iters: 800, epoch: 2 | loss: 0.2937041
	speed: 0.6795s/iter; left time: 6031.5944s
	iters: 900, epoch: 2 | loss: 0.2910301
	speed: 0.6791s/iter; left time: 5959.6591s
	iters: 1000, epoch: 2 | loss: 0.2348538
	speed: 0.6796s/iter; left time: 5896.1219s
Epoch: 2 cost time: 741.5286200046539
Epoch: 2, Steps: 1075 | Train Loss: 0.2812002 Vali Loss: 0.4224879 Test Loss: 0.3564807
Validation loss decreased (0.446007 --> 0.422488).  Saving model ...
The current model save path is: ./checkpoints/long_term_forecast_ETTm1_96_96_LDM4TS_ETTm1_ftM_sl96_ll48_pl96_dm128_fs1_1/checkpoint.pth
Updating learning rate to 0.0005
	iters: 100, epoch: 3 | loss: 0.2985314
	speed: 6.2343s/iter; left time: 52998.1064s
	iters: 200, epoch: 3 | loss: 0.2902957
	speed: 0.6821s/iter; left time: 5730.3006s
	iters: 300, epoch: 3 | loss: 0.2807212
	speed: 0.6819s/iter; left time: 5660.6016s
	iters: 400, epoch: 3 | loss: 0.2504413
	speed: 0.6809s/iter; left time: 5584.0630s
	iters: 500, epoch: 3 | loss: 0.2316165
	speed: 0.6800s/iter; left time: 5508.7039s
	iters: 600, epoch: 3 | loss: 0.2563203
	speed: 0.6788s/iter; left time: 5430.9752s
	iters: 700, epoch: 3 | loss: 0.2665094
	speed: 0.6789s/iter; left time: 5364.0352s
	iters: 800, epoch: 3 | loss: 0.2009201
	speed: 0.6790s/iter; left time: 5297.2113s
	iters: 900, epoch: 3 | loss: 0.2290999
	speed: 0.6782s/iter; left time: 5222.6158s
	iters: 1000, epoch: 3 | loss: 0.2292598
	speed: 0.6795s/iter; left time: 5164.5954s
Epoch: 3 cost time: 731.2386145591736
Epoch: 3, Steps: 1075 | Train Loss: 0.2560292 Vali Loss: 0.4301367 Test Loss: 0.3594498
EarlyStopping counter: 1 out of 3
Updating learning rate to 0.00025
	iters: 100, epoch: 4 | loss: 0.2598239
	speed: 6.2470s/iter; left time: 46390.0877s
	iters: 200, epoch: 4 | loss: 0.2259214
	speed: 0.6833s/iter; left time: 5005.6940s
	iters: 300, epoch: 4 | loss: 0.2281323
	speed: 0.6840s/iter; left time: 4942.8189s
	iters: 400, epoch: 4 | loss: 0.2382897
	speed: 0.6796s/iter; left time: 4842.5003s
	iters: 500, epoch: 4 | loss: 0.2372126
	speed: 0.6802s/iter; left time: 4778.9701s
	iters: 600, epoch: 4 | loss: 0.2812341
	speed: 0.6819s/iter; left time: 4722.7211s
	iters: 700, epoch: 4 | loss: 0.2288619
	speed: 0.6828s/iter; left time: 4660.4850s
	iters: 800, epoch: 4 | loss: 0.2723930
	speed: 0.6784s/iter; left time: 4563.0785s
	iters: 900, epoch: 4 | loss: 0.2572784
	speed: 0.6814s/iter; left time: 4514.8852s
	iters: 1000, epoch: 4 | loss: 0.2132701
	speed: 0.6799s/iter; left time: 4436.8840s
Epoch: 4 cost time: 733.1203598976135
Epoch: 4, Steps: 1075 | Train Loss: 0.2395305 Vali Loss: 0.4502096 Test Loss: 0.3679620
EarlyStopping counter: 2 out of 3
Updating learning rate to 0.000125
	iters: 100, epoch: 5 | loss: 0.1940654
	speed: 7.0645s/iter; left time: 44866.7058s
	iters: 200, epoch: 5 | loss: 0.2369469
	speed: 2.6330s/iter; left time: 16458.6241s
	iters: 300, epoch: 5 | loss: 0.2573769
	speed: 2.6418s/iter; left time: 16249.6294s
	iters: 400, epoch: 5 | loss: 0.1953558
	speed: 2.4827s/iter; left time: 15022.6479s
	iters: 500, epoch: 5 | loss: 0.2186185
	speed: 2.6284s/iter; left time: 15641.3348s
	iters: 600, epoch: 5 | loss: 0.2215603
	speed: 2.4701s/iter; left time: 14452.7646s
	iters: 700, epoch: 5 | loss: 0.2061349
	speed: 2.6130s/iter; left time: 15027.5224s
	iters: 800, epoch: 5 | loss: 0.2826022
	speed: 2.6324s/iter; left time: 14875.6179s
	iters: 900, epoch: 5 | loss: 0.2338768
	speed: 2.4898s/iter; left time: 13820.6225s
	iters: 1000, epoch: 5 | loss: 0.2153798
	speed: 2.6402s/iter; left time: 14391.8239s
Epoch: 5 cost time: 2665.8712413311005
Epoch: 5, Steps: 1075 | Train Loss: 0.2305978 Vali Loss: 0.4766262 Test Loss: 0.3716543
EarlyStopping counter: 3 out of 3
Early stopping
>>>>>>>testing : long_term_forecast_ETTm1_96_96_LDM4TS_ETTm1_ftM_sl96_ll48_pl96_dm128_fs1_1<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
test 11425
test shape: (11425, 96, 7) (11425, 96, 7)
test shape: (11425, 96, 7) (11425, 96, 7)
mse:0.3571842908859253, mae:0.3857143521308899, dtw:-999
Use GPU: cuda:0
dataset description: The Electricity Transformer Temperature (ETT) is a crucial indicator in the electric power long-term deployment. This dataset consists of 2 years data from two separated counties in China. To explore the granularity on the Long sequence time-series forecasting (LSTF) problem, different subsets are created, {ETTh1, ETTh2} for 1-hour-level and ETTm1 for 15-minutes-level. Each data point consists of the target value ”oil temperature” and 6 power load features. The train/val/test is 12/4/4 months.


Learnable model parameters: 4,334,213
Total model parameters: 306,952,556
>>>>>>>start training : long_term_forecast_ETTm1_96_96_LDM4TS_ETTm1_ftM_sl96_ll48_pl96_dm128_fs1_2>>>>>>>>>>>>>>>>>>>>>>>>>>
train 34369
val 11425
test 11425
	iters: 100, epoch: 1 | loss: 0.3797036
	speed: 2.5410s/iter; left time: 27064.7012s
	iters: 200, epoch: 1 | loss: 0.2375211
	speed: 2.6808s/iter; left time: 28285.2575s
	iters: 300, epoch: 1 | loss: 0.4330680
	speed: 2.5058s/iter; left time: 26188.4468s
	iters: 400, epoch: 1 | loss: 0.3128761
	speed: 2.6748s/iter; left time: 27686.7577s
	iters: 500, epoch: 1 | loss: 0.2504323
	speed: 2.6374s/iter; left time: 27035.9694s
	iters: 600, epoch: 1 | loss: 0.2923906
	speed: 2.5256s/iter; left time: 25637.7248s
	iters: 700, epoch: 1 | loss: 0.3107488
	speed: 2.6579s/iter; left time: 26714.4859s
	iters: 800, epoch: 1 | loss: 0.2983908
	speed: 2.4789s/iter; left time: 24668.0299s
	iters: 900, epoch: 1 | loss: 0.3058806
	speed: 2.6612s/iter; left time: 26215.1344s
	iters: 1000, epoch: 1 | loss: 0.2420824
	speed: 2.6673s/iter; left time: 26008.6788s
Epoch: 1 cost time: 2786.1839570999146
Epoch: 1, Steps: 1075 | Train Loss: 0.3126483 Vali Loss: 0.4233059 Test Loss: 0.3640421
Validation loss decreased (inf --> 0.423306).  Saving model ...
The current model save path is: ./checkpoints/long_term_forecast_ETTm1_96_96_LDM4TS_ETTm1_ftM_sl96_ll48_pl96_dm128_fs1_2/checkpoint.pth
Updating learning rate to 0.001
	iters: 100, epoch: 2 | loss: 0.3200305
	speed: 23.2757s/iter; left time: 222888.5655s
	iters: 200, epoch: 2 | loss: 0.2629568
	speed: 2.7165s/iter; left time: 25741.8576s
	iters: 300, epoch: 2 | loss: 0.2866176
	speed: 2.5229s/iter; left time: 23654.8064s
	iters: 400, epoch: 2 | loss: 0.2600973
	speed: 2.6670s/iter; left time: 24739.1949s
	iters: 500, epoch: 2 | loss: 0.2760592
	speed: 2.6972s/iter; left time: 24749.8485s
	iters: 600, epoch: 2 | loss: 0.2091963
	speed: 2.4990s/iter; left time: 22681.0717s
	iters: 700, epoch: 2 | loss: 0.2351320
	speed: 2.6473s/iter; left time: 23762.4136s
	iters: 800, epoch: 2 | loss: 0.2606702
	speed: 2.6145s/iter; left time: 23206.0747s
	iters: 900, epoch: 2 | loss: 0.2619265
	speed: 2.4650s/iter; left time: 21632.7838s
	iters: 1000, epoch: 2 | loss: 0.3005791
	speed: 2.6467s/iter; left time: 22962.8280s
Epoch: 2 cost time: 2788.5674974918365
Epoch: 2, Steps: 1075 | Train Loss: 0.2780541 Vali Loss: 0.4317470 Test Loss: 0.3356576
EarlyStopping counter: 1 out of 3
Updating learning rate to 0.0005
	iters: 100, epoch: 3 | loss: 0.2728865
	speed: 22.7300s/iter; left time: 193227.7155s
	iters: 200, epoch: 3 | loss: 0.2475443
	speed: 2.6105s/iter; left time: 21930.8739s
	iters: 300, epoch: 3 | loss: 0.2614090
	speed: 2.6365s/iter; left time: 21885.3738s
	iters: 400, epoch: 3 | loss: 0.2367239
	speed: 2.4561s/iter; left time: 20142.5536s
	iters: 500, epoch: 3 | loss: 0.1977994
	speed: 2.6346s/iter; left time: 21342.7945s
	iters: 600, epoch: 3 | loss: 0.2959554
	speed: 2.6504s/iter; left time: 21205.8481s
	iters: 700, epoch: 3 | loss: 0.2319022
	speed: 2.4698s/iter; left time: 19514.1853s
	iters: 800, epoch: 3 | loss: 0.2271649
	speed: 2.6527s/iter; left time: 20694.0175s
	iters: 900, epoch: 3 | loss: 0.2517043
	speed: 2.4325s/iter; left time: 18732.7528s
	iters: 1000, epoch: 3 | loss: 0.2710718
	speed: 2.6140s/iter; left time: 19868.8722s
Epoch: 3 cost time: 2758.4051666259766
Epoch: 3, Steps: 1075 | Train Loss: 0.2557245 Vali Loss: 0.4350695 Test Loss: 0.3488054
EarlyStopping counter: 2 out of 3
Updating learning rate to 0.00025
	iters: 100, epoch: 4 | loss: 0.2203077
	speed: 23.1138s/iter; left time: 171643.0425s
	iters: 200, epoch: 4 | loss: 0.2569720
	speed: 2.4821s/iter; left time: 18183.7911s
	iters: 300, epoch: 4 | loss: 0.2274918
	speed: 2.6171s/iter; left time: 18911.0461s
	iters: 400, epoch: 4 | loss: 0.2461594
	speed: 2.6366s/iter; left time: 18788.2659s
	iters: 500, epoch: 4 | loss: 0.3418716
	speed: 1.4091s/iter; left time: 9900.2941s
	iters: 600, epoch: 4 | loss: 0.2275122
	speed: 0.7393s/iter; left time: 5120.4055s
	iters: 700, epoch: 4 | loss: 0.2362027
	speed: 0.7469s/iter; left time: 5098.2656s
	iters: 800, epoch: 4 | loss: 0.2207109
	speed: 0.7442s/iter; left time: 5005.5677s
	iters: 900, epoch: 4 | loss: 0.1996095
	speed: 0.7414s/iter; left time: 4912.5763s
	iters: 1000, epoch: 4 | loss: 0.2334896
	speed: 0.7431s/iter; left time: 4849.2199s
Epoch: 4 cost time: 1603.7112905979156
Epoch: 4, Steps: 1075 | Train Loss: 0.2396139 Vali Loss: 0.4570669 Test Loss: 0.3698216
EarlyStopping counter: 3 out of 3
Early stopping
>>>>>>>testing : long_term_forecast_ETTm1_96_96_LDM4TS_ETTm1_ftM_sl96_ll48_pl96_dm128_fs1_2<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
test 11425
test shape: (11425, 96, 7) (11425, 96, 7)
test shape: (11425, 96, 7) (11425, 96, 7)
mse:0.36486586928367615, mae:0.37788596749305725, dtw:-999
True
Args in experiment:
[1mBasic Config[0m
  Task Name:          long_term_forecast  Is Training:        1                   
  Model ID:           ETTm1_192_192       Model:              LDM4TS              

[1mData Loader[0m
  Data:               ETTm1               Root Path:          ./dataset/ETT-small/
  Data Path:          ETTm1.csv           Features:           M                   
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
>>>>>>>start training : long_term_forecast_ETTm1_192_192_LDM4TS_ETTm1_ftM_sl192_ll48_pl192_dm128_fs1_0>>>>>>>>>>>>>>>>>>>>>>>>>>
train 34177
val 11329
test 11329
	iters: 100, epoch: 1 | loss: 0.2965913
	speed: 1.1997s/iter; left time: 12705.5440s
	iters: 200, epoch: 1 | loss: 0.4079184
	speed: 1.1805s/iter; left time: 12384.4459s
	iters: 300, epoch: 1 | loss: 0.3689936
	speed: 1.1872s/iter; left time: 12335.8909s
	iters: 400, epoch: 1 | loss: 0.3087840
	speed: 1.1851s/iter; left time: 12195.5710s
	iters: 500, epoch: 1 | loss: 0.3010993
	speed: 1.1891s/iter; left time: 12118.3951s
	iters: 600, epoch: 1 | loss: 0.2821280
	speed: 1.1779s/iter; left time: 11886.5449s
	iters: 700, epoch: 1 | loss: 0.3493614
	speed: 1.1812s/iter; left time: 11801.0069s
	iters: 800, epoch: 1 | loss: 0.2836329
	speed: 1.1887s/iter; left time: 11757.2091s
	iters: 900, epoch: 1 | loss: 0.2869438
	speed: 1.1818s/iter; left time: 11571.1550s
	iters: 1000, epoch: 1 | loss: 0.3152840
	speed: 1.1866s/iter; left time: 11499.8174s
Epoch: 1 cost time: 1266.3635511398315
Epoch: 1, Steps: 1069 | Train Loss: 0.3218744 Vali Loss: 0.4868215 Test Loss: 0.3429774
Validation loss decreased (inf --> 0.486822).  Saving model ...
The current model save path is: ./checkpoints/long_term_forecast_ETTm1_192_192_LDM4TS_ETTm1_ftM_sl192_ll48_pl192_dm128_fs1_0/checkpoint.pth
Updating learning rate to 0.001
	iters: 100, epoch: 2 | loss: 0.2647093
	speed: 10.6970s/iter; left time: 101857.2678s
	iters: 200, epoch: 2 | loss: 0.2734698
	speed: 1.1922s/iter; left time: 11233.3749s
	iters: 300, epoch: 2 | loss: 0.3434674
	speed: 1.1837s/iter; left time: 11034.4608s
	iters: 400, epoch: 2 | loss: 0.3047152
	speed: 1.1938s/iter; left time: 11009.1066s
	iters: 500, epoch: 2 | loss: 0.2527120
	speed: 1.1930s/iter; left time: 10882.4221s
	iters: 600, epoch: 2 | loss: 0.3036018
	speed: 1.1916s/iter; left time: 10750.9358s
	iters: 700, epoch: 2 | loss: 0.2773911
	speed: 1.1882s/iter; left time: 10601.0125s
	iters: 800, epoch: 2 | loss: 0.3028909
	speed: 1.1949s/iter; left time: 10541.3103s
	iters: 900, epoch: 2 | loss: 0.2390270
	speed: 1.1936s/iter; left time: 10410.8597s
	iters: 1000, epoch: 2 | loss: 0.2182843
	speed: 1.1947s/iter; left time: 10301.0745s
Epoch: 2 cost time: 1272.4853880405426
Epoch: 2, Steps: 1069 | Train Loss: 0.2861660 Vali Loss: 0.5264685 Test Loss: 0.3788523
EarlyStopping counter: 1 out of 3
Updating learning rate to 0.0005
	iters: 100, epoch: 3 | loss: 0.2426021
	speed: 10.6197s/iter; left time: 89768.3750s
	iters: 200, epoch: 3 | loss: 0.2710232
	speed: 1.2031s/iter; left time: 10049.4943s
	iters: 300, epoch: 3 | loss: 0.2140265
	speed: 1.1973s/iter; left time: 9881.7279s
	iters: 400, epoch: 3 | loss: 0.2282498
	speed: 1.2002s/iter; left time: 9785.2807s
	iters: 500, epoch: 3 | loss: 0.2932963
	speed: 1.1945s/iter; left time: 9619.5769s
	iters: 600, epoch: 3 | loss: 0.3434389
	speed: 1.2070s/iter; left time: 9598.9719s
	iters: 700, epoch: 3 | loss: 0.2179904
	speed: 1.1933s/iter; left time: 9370.7435s
	iters: 800, epoch: 3 | loss: 0.2084211
	speed: 1.2162s/iter; left time: 9429.4899s
	iters: 900, epoch: 3 | loss: 0.2591510
	speed: 1.2007s/iter; left time: 9188.6089s
	iters: 1000, epoch: 3 | loss: 0.2351030
	speed: 1.1927s/iter; left time: 9008.3081s
Epoch: 3 cost time: 1282.6469695568085
Epoch: 3, Steps: 1069 | Train Loss: 0.2547471 Vali Loss: 0.5512291 Test Loss: 0.3994849
EarlyStopping counter: 2 out of 3
Updating learning rate to 0.00025
	iters: 100, epoch: 4 | loss: 0.2249183
	speed: 10.6682s/iter; left time: 78773.9571s
	iters: 200, epoch: 4 | loss: 0.2309066
	speed: 1.1904s/iter; left time: 8670.6713s
	iters: 300, epoch: 4 | loss: 0.2086646
	speed: 1.1899s/iter; left time: 8548.5166s
	iters: 400, epoch: 4 | loss: 0.2339277
	speed: 1.1846s/iter; left time: 8392.0452s
	iters: 500, epoch: 4 | loss: 0.2788089
	speed: 1.1931s/iter; left time: 8332.8630s
	iters: 600, epoch: 4 | loss: 0.2104708
	speed: 1.2017s/iter; left time: 8272.3740s
	iters: 700, epoch: 4 | loss: 0.2730036
	speed: 1.1939s/iter; left time: 8099.3861s
	iters: 800, epoch: 4 | loss: 0.2373166
	speed: 1.1965s/iter; left time: 7997.2719s
	iters: 900, epoch: 4 | loss: 0.2036822
	speed: 1.2000s/iter; left time: 7900.5018s
	iters: 1000, epoch: 4 | loss: 0.2143655
	speed: 1.1989s/iter; left time: 7773.4238s
Epoch: 4 cost time: 1275.488511800766
Epoch: 4, Steps: 1069 | Train Loss: 0.2313986 Vali Loss: 0.5459393 Test Loss: 0.3952108
EarlyStopping counter: 3 out of 3
Early stopping
>>>>>>>testing : long_term_forecast_ETTm1_192_192_LDM4TS_ETTm1_ftM_sl192_ll48_pl192_dm128_fs1_0<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
test 11329
test shape: (11329, 192, 7) (11329, 192, 7)
test shape: (11329, 192, 7) (11329, 192, 7)
mse:0.34289616346359253, mae:0.37562641501426697, dtw:-999
Use GPU: cuda:0
dataset description: The Electricity Transformer Temperature (ETT) is a crucial indicator in the electric power long-term deployment. This dataset consists of 2 years data from two separated counties in China. To explore the granularity on the Long sequence time-series forecasting (LSTF) problem, different subsets are created, {ETTh1, ETTh2} for 1-hour-level and ETTm1 for 15-minutes-level. Each data point consists of the target value ”oil temperature” and 6 power load features. The train/val/test is 12/4/4 months.


Learnable model parameters: 4,951,589
Total model parameters: 307,569,932
>>>>>>>start training : long_term_forecast_ETTm1_192_192_LDM4TS_ETTm1_ftM_sl192_ll48_pl192_dm128_fs1_1>>>>>>>>>>>>>>>>>>>>>>>>>>
train 34177
val 11329
test 11329
	iters: 100, epoch: 1 | loss: 0.3497394
	speed: 4.3738s/iter; left time: 46322.9057s
	iters: 200, epoch: 1 | loss: 0.3027311
	speed: 3.7214s/iter; left time: 39040.8411s
	iters: 300, epoch: 1 | loss: 0.2810502
	speed: 4.8286s/iter; left time: 50174.3991s
	iters: 400, epoch: 1 | loss: 0.3762334
	speed: 4.6619s/iter; left time: 47975.2950s
	iters: 500, epoch: 1 | loss: 0.2898266
	speed: 4.6423s/iter; left time: 47310.1568s
	iters: 600, epoch: 1 | loss: 0.2864841
	speed: 4.7492s/iter; left time: 47923.7608s
	iters: 700, epoch: 1 | loss: 0.3319931
	speed: 4.5641s/iter; left time: 45599.8796s
	iters: 800, epoch: 1 | loss: 0.3412301
	speed: 4.6436s/iter; left time: 45929.7175s
	iters: 900, epoch: 1 | loss: 0.2655428
	speed: 4.8059s/iter; left time: 47054.6083s
	iters: 1000, epoch: 1 | loss: 0.2756737
	speed: 4.6080s/iter; left time: 44656.2166s
Epoch: 1 cost time: 4867.875872373581
Epoch: 1, Steps: 1069 | Train Loss: 0.3241443 Vali Loss: 0.4970161 Test Loss: 0.3615441
Validation loss decreased (inf --> 0.497016).  Saving model ...
The current model save path is: ./checkpoints/long_term_forecast_ETTm1_192_192_LDM4TS_ETTm1_ftM_sl192_ll48_pl192_dm128_fs1_1/checkpoint.pth
Updating learning rate to 0.001
	iters: 100, epoch: 2 | loss: 0.3243129
	speed: 41.3492s/iter; left time: 393727.2989s
	iters: 200, epoch: 2 | loss: 0.2741975
	speed: 4.5784s/iter; left time: 43138.0598s
	iters: 300, epoch: 2 | loss: 0.3045899
	speed: 4.6342s/iter; left time: 43199.7772s
	iters: 400, epoch: 2 | loss: 0.2790967
	speed: 4.7147s/iter; left time: 43479.0694s
	iters: 500, epoch: 2 | loss: 0.3180721
	speed: 4.6162s/iter; left time: 42109.1116s
	iters: 600, epoch: 2 | loss: 0.3050894
	speed: 4.5670s/iter; left time: 41203.1356s
	iters: 700, epoch: 2 | loss: 0.3035033
	speed: 4.7664s/iter; left time: 42525.8387s
	iters: 800, epoch: 2 | loss: 0.2505049
	speed: 4.5853s/iter; left time: 40451.1403s
	iters: 900, epoch: 2 | loss: 0.2314086
	speed: 4.5996s/iter; left time: 40117.3927s
	iters: 1000, epoch: 2 | loss: 0.2410157
	speed: 4.7853s/iter; left time: 41258.7914s
Epoch: 2 cost time: 4957.356004238129
Epoch: 2, Steps: 1069 | Train Loss: 0.2874971 Vali Loss: 0.5183700 Test Loss: 0.3758108
EarlyStopping counter: 1 out of 3
Updating learning rate to 0.0005
	iters: 100, epoch: 3 | loss: 0.3269216
	speed: 32.2823s/iter; left time: 272882.1306s
	iters: 200, epoch: 3 | loss: 0.2960542
	speed: 1.1784s/iter; left time: 9842.9259s
	iters: 300, epoch: 3 | loss: 0.2369877
	speed: 1.1763s/iter; left time: 9707.6641s
	iters: 400, epoch: 3 | loss: 0.2514656
	speed: 1.1794s/iter; left time: 9615.3691s
	iters: 500, epoch: 3 | loss: 0.2536803
	speed: 1.1838s/iter; left time: 9532.8625s
	iters: 600, epoch: 3 | loss: 0.2555840
	speed: 1.1803s/iter; left time: 9387.1018s
	iters: 700, epoch: 3 | loss: 0.2282810
	speed: 1.1833s/iter; left time: 9292.1344s
	iters: 800, epoch: 3 | loss: 0.2874947
	speed: 1.1895s/iter; left time: 9222.4873s
	iters: 900, epoch: 3 | loss: 0.2169914
	speed: 1.1753s/iter; left time: 8994.5118s
	iters: 1000, epoch: 3 | loss: 0.2184173
	speed: 1.1808s/iter; left time: 8918.3630s
Epoch: 3 cost time: 1262.081140756607
Epoch: 3, Steps: 1069 | Train Loss: 0.2540665 Vali Loss: 0.5281434 Test Loss: 0.3719736
EarlyStopping counter: 2 out of 3
Updating learning rate to 0.00025
	iters: 100, epoch: 4 | loss: 0.2484559
	speed: 11.9848s/iter; left time: 88495.9409s
	iters: 200, epoch: 4 | loss: 0.2144257
	speed: 1.2015s/iter; left time: 8751.7688s
	iters: 300, epoch: 4 | loss: 0.2414454
	speed: 1.1813s/iter; left time: 8486.5120s
	iters: 400, epoch: 4 | loss: 0.2632563
	speed: 1.1678s/iter; left time: 8272.8030s
	iters: 500, epoch: 4 | loss: 0.2122023
	speed: 1.1715s/iter; left time: 8181.7534s
	iters: 600, epoch: 4 | loss: 0.2575823
	speed: 2.2854s/iter; left time: 15732.3539s
	iters: 700, epoch: 4 | loss: 0.2146376
	speed: 1.5263s/iter; left time: 10354.4646s
	iters: 800, epoch: 4 | loss: 0.2539285
	speed: 1.1739s/iter; left time: 7846.0840s
	iters: 900, epoch: 4 | loss: 0.2041024
	speed: 1.1741s/iter; left time: 7730.4278s
	iters: 1000, epoch: 4 | loss: 0.2108961
	speed: 1.1704s/iter; left time: 7589.1708s
Epoch: 4 cost time: 1403.677728176117
Epoch: 4, Steps: 1069 | Train Loss: 0.2299721 Vali Loss: 0.5791818 Test Loss: 0.4043741
EarlyStopping counter: 3 out of 3
Early stopping
>>>>>>>testing : long_term_forecast_ETTm1_192_192_LDM4TS_ETTm1_ftM_sl192_ll48_pl192_dm128_fs1_1<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
test 11329
test shape: (11329, 192, 7) (11329, 192, 7)
test shape: (11329, 192, 7) (11329, 192, 7)
mse:0.36160096526145935, mae:0.3927250802516937, dtw:-999
Use GPU: cuda:0
dataset description: The Electricity Transformer Temperature (ETT) is a crucial indicator in the electric power long-term deployment. This dataset consists of 2 years data from two separated counties in China. To explore the granularity on the Long sequence time-series forecasting (LSTF) problem, different subsets are created, {ETTh1, ETTh2} for 1-hour-level and ETTm1 for 15-minutes-level. Each data point consists of the target value ”oil temperature” and 6 power load features. The train/val/test is 12/4/4 months.


Learnable model parameters: 4,951,589
Total model parameters: 307,569,932
>>>>>>>start training : long_term_forecast_ETTm1_192_192_LDM4TS_ETTm1_ftM_sl192_ll48_pl192_dm128_fs1_2>>>>>>>>>>>>>>>>>>>>>>>>>>
train 34177
val 11329
test 11329
	iters: 100, epoch: 1 | loss: 0.3371021
	speed: 1.1845s/iter; left time: 12544.5557s
	iters: 200, epoch: 1 | loss: 0.3598196
	speed: 1.1762s/iter; left time: 12339.4575s
	iters: 300, epoch: 1 | loss: 0.3172688
	speed: 1.1758s/iter; left time: 12217.9871s
	iters: 400, epoch: 1 | loss: 0.3074746
	speed: 1.1734s/iter; left time: 12075.0109s
	iters: 500, epoch: 1 | loss: 0.3145377
	speed: 1.1696s/iter; left time: 11919.4030s
	iters: 600, epoch: 1 | loss: 0.2785599
	speed: 1.1669s/iter; left time: 11775.4006s
	iters: 700, epoch: 1 | loss: 0.3205253
	speed: 1.1783s/iter; left time: 11772.2186s
	iters: 800, epoch: 1 | loss: 0.3112436
	speed: 1.1664s/iter; left time: 11537.2480s
	iters: 900, epoch: 1 | loss: 0.3331253
	speed: 1.1720s/iter; left time: 11474.9021s
	iters: 1000, epoch: 1 | loss: 0.3561031
	speed: 1.1671s/iter; left time: 11310.6694s
Epoch: 1 cost time: 1253.7887275218964
Epoch: 1, Steps: 1069 | Train Loss: 0.3228194 Vali Loss: 0.5300192 Test Loss: 0.3789262
Validation loss decreased (inf --> 0.530019).  Saving model ...
The current model save path is: ./checkpoints/long_term_forecast_ETTm1_192_192_LDM4TS_ETTm1_ftM_sl192_ll48_pl192_dm128_fs1_2/checkpoint.pth
Updating learning rate to 0.001
	iters: 100, epoch: 2 | loss: 0.2858447
	speed: 10.5929s/iter; left time: 100865.9954s
	iters: 200, epoch: 2 | loss: 0.2624781
	speed: 1.1770s/iter; left time: 11089.8253s
	iters: 300, epoch: 2 | loss: 0.2606753
	speed: 1.1759s/iter; left time: 10961.7208s
	iters: 400, epoch: 2 | loss: 0.3547302
	speed: 1.1757s/iter; left time: 10841.8893s
	iters: 500, epoch: 2 | loss: 0.3067158
	speed: 1.1733s/iter; left time: 10702.4049s
	iters: 600, epoch: 2 | loss: 0.2323363
	speed: 1.1706s/iter; left time: 10561.1160s
	iters: 700, epoch: 2 | loss: 0.2508885
	speed: 1.1674s/iter; left time: 10415.8765s
	iters: 800, epoch: 2 | loss: 0.2972462
	speed: 1.1709s/iter; left time: 10329.8243s
	iters: 900, epoch: 2 | loss: 0.3325276
	speed: 1.1743s/iter; left time: 10242.5395s
	iters: 1000, epoch: 2 | loss: 0.2933114
	speed: 1.1783s/iter; left time: 10159.0678s
Epoch: 2 cost time: 1255.3478820323944
Epoch: 2, Steps: 1069 | Train Loss: 0.2882161 Vali Loss: 0.5267810 Test Loss: 0.4099832
Validation loss decreased (0.530019 --> 0.526781).  Saving model ...
The current model save path is: ./checkpoints/long_term_forecast_ETTm1_192_192_LDM4TS_ETTm1_ftM_sl192_ll48_pl192_dm128_fs1_2/checkpoint.pth
Updating learning rate to 0.0005
	iters: 100, epoch: 3 | loss: 0.2362968
	speed: 10.6245s/iter; left time: 89808.7396s
	iters: 200, epoch: 3 | loss: 0.2633745
	speed: 1.1920s/iter; left time: 9956.8619s
	iters: 300, epoch: 3 | loss: 0.2311712
	speed: 1.1839s/iter; left time: 9771.0010s
	iters: 400, epoch: 3 | loss: 0.2395003
	speed: 1.1863s/iter; left time: 9671.8415s
	iters: 500, epoch: 3 | loss: 0.2556115
	speed: 1.1790s/iter; left time: 9494.2118s
	iters: 600, epoch: 3 | loss: 0.2447448
	speed: 1.1782s/iter; left time: 9370.3435s
	iters: 700, epoch: 3 | loss: 0.2529299
	speed: 1.1795s/iter; left time: 9262.7126s
	iters: 800, epoch: 3 | loss: 0.2508400
	speed: 1.1771s/iter; left time: 9125.7582s
	iters: 900, epoch: 3 | loss: 0.2595521
	speed: 1.1792s/iter; left time: 9024.7347s
	iters: 1000, epoch: 3 | loss: 0.2287174
	speed: 1.1792s/iter; left time: 8906.1597s
Epoch: 3 cost time: 1263.3813784122467
Epoch: 3, Steps: 1069 | Train Loss: 0.2536669 Vali Loss: 0.5432271 Test Loss: 0.3900268
EarlyStopping counter: 1 out of 3
Updating learning rate to 0.00025
	iters: 100, epoch: 4 | loss: 0.2077975
	speed: 10.5833s/iter; left time: 78147.4169s
	iters: 200, epoch: 4 | loss: 0.2346374
	speed: 1.1789s/iter; left time: 8587.0056s
	iters: 300, epoch: 4 | loss: 0.2308626
	speed: 1.1803s/iter; left time: 8479.4269s
	iters: 400, epoch: 4 | loss: 0.2319425
	speed: 1.1735s/iter; left time: 8313.0115s
	iters: 500, epoch: 4 | loss: 0.2597428
	speed: 1.1729s/iter; left time: 8191.8079s
	iters: 600, epoch: 4 | loss: 0.2340175
	speed: 1.1782s/iter; left time: 8110.8643s
	iters: 700, epoch: 4 | loss: 0.2021492
	speed: 1.1729s/iter; left time: 7957.2324s
	iters: 800, epoch: 4 | loss: 0.2019004
	speed: 1.1705s/iter; left time: 7823.6204s
	iters: 900, epoch: 4 | loss: 0.2613645
	speed: 1.1722s/iter; left time: 7717.4474s
	iters: 1000, epoch: 4 | loss: 0.2131581
	speed: 1.1710s/iter; left time: 7592.6114s
Epoch: 4 cost time: 1256.1448526382446
Epoch: 4, Steps: 1069 | Train Loss: 0.2299718 Vali Loss: 0.5566247 Test Loss: 0.3817633
EarlyStopping counter: 2 out of 3
Updating learning rate to 0.000125
	iters: 100, epoch: 5 | loss: 0.1979194
	speed: 10.5487s/iter; left time: 66614.7496s
	iters: 200, epoch: 5 | loss: 0.2092899
	speed: 1.1706s/iter; left time: 7275.2704s
	iters: 300, epoch: 5 | loss: 0.2131460
	speed: 1.1689s/iter; left time: 7147.7580s
	iters: 400, epoch: 5 | loss: 0.2480016
	speed: 1.1698s/iter; left time: 7036.4523s
	iters: 500, epoch: 5 | loss: 0.2068899
	speed: 1.1686s/iter; left time: 6912.0501s
	iters: 600, epoch: 5 | loss: 0.1927575
	speed: 1.1716s/iter; left time: 6812.8073s
	iters: 700, epoch: 5 | loss: 0.2057731
	speed: 1.1685s/iter; left time: 6677.8401s
	iters: 800, epoch: 5 | loss: 0.1911700
	speed: 1.1722s/iter; left time: 6582.0559s
	iters: 900, epoch: 5 | loss: 0.2364205
	speed: 1.1880s/iter; left time: 6551.6074s
	iters: 1000, epoch: 5 | loss: 0.1990153
	speed: 1.1687s/iter; left time: 6328.2955s
Epoch: 5 cost time: 1252.0017731189728
Epoch: 5, Steps: 1069 | Train Loss: 0.2167959 Vali Loss: 0.5641516 Test Loss: 0.3895653
EarlyStopping counter: 3 out of 3
Early stopping
>>>>>>>testing : long_term_forecast_ETTm1_192_192_LDM4TS_ETTm1_ftM_sl192_ll48_pl192_dm128_fs1_2<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
test 11329
test shape: (11329, 192, 7) (11329, 192, 7)
test shape: (11329, 192, 7) (11329, 192, 7)
mse:0.40999606251716614, mae:0.4163006544113159, dtw:-999
True
Args in experiment:
[1mBasic Config[0m
  Task Name:          long_term_forecast  Is Training:        1                   
  Model ID:           ETTm1_336_336       Model:              LDM4TS              

[1mData Loader[0m
  Data:               ETTm1               Root Path:          ./dataset/ETT-small/
  Data Path:          ETTm1.csv           Features:           M                   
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
>>>>>>>start training : long_term_forecast_ETTm1_336_336_LDM4TS_ETTm1_ftM_sl336_ll48_pl336_dm128_fs1_0>>>>>>>>>>>>>>>>>>>>>>>>>>
train 33889
val 11185
test 11185
	iters: 100, epoch: 1 | loss: 0.4400703
	speed: 16.6362s/iter; left time: 174696.3355s
	iters: 200, epoch: 1 | loss: 0.3198802
	speed: 29.6884s/iter; left time: 308788.7918s
	iters: 300, epoch: 1 | loss: 0.3667024
	speed: 29.0567s/iter; left time: 299313.4841s
	iters: 400, epoch: 1 | loss: 0.3912833
	speed: 29.4103s/iter; left time: 300014.7763s
	iters: 500, epoch: 1 | loss: 0.4123250
	speed: 29.3439s/iter; left time: 296402.7711s
	iters: 600, epoch: 1 | loss: 0.3101096
	speed: 28.5212s/iter; left time: 285240.4538s
	iters: 700, epoch: 1 | loss: 0.3025461
	speed: 29.4609s/iter; left time: 291692.3553s
	iters: 800, epoch: 1 | loss: 0.3206444
	speed: 29.6444s/iter; left time: 290544.3284s
	iters: 900, epoch: 1 | loss: 0.3289502
	speed: 28.9938s/iter; left time: 281268.8185s
	iters: 1000, epoch: 1 | loss: 0.2929011
	speed: 28.9904s/iter; left time: 278337.0718s
Epoch: 1 cost time: 29709.805180311203
Epoch: 1, Steps: 1060 | Train Loss: 0.3475117 Vali Loss: 0.6719268 Test Loss: 0.3868089
Validation loss decreased (inf --> 0.671927).  Saving model ...
The current model save path is: ./checkpoints/long_term_forecast_ETTm1_336_336_LDM4TS_ETTm1_ftM_sl336_ll48_pl336_dm128_fs1_0/checkpoint.pth
Updating learning rate to 0.001
	iters: 100, epoch: 2 | loss: 0.3172670
	speed: 313.5790s/iter; left time: 2960499.2414s
	iters: 200, epoch: 2 | loss: 0.3123645
	speed: 8.7660s/iter; left time: 81883.0636s
	iters: 300, epoch: 2 | loss: 0.3004423
	speed: 8.8496s/iter; left time: 81779.3710s
	iters: 400, epoch: 2 | loss: 0.2785741
	speed: 8.7728s/iter; left time: 80192.5815s
	iters: 500, epoch: 2 | loss: 0.2572187
	speed: 8.8836s/iter; left time: 80316.8257s
	iters: 600, epoch: 2 | loss: 0.2751981
	speed: 8.7974s/iter; left time: 78657.1885s
	iters: 700, epoch: 2 | loss: 0.2541757
	speed: 8.7738s/iter; left time: 77569.0452s
	iters: 800, epoch: 2 | loss: 0.2985490
	speed: 8.7683s/iter; left time: 76644.0153s
	iters: 900, epoch: 2 | loss: 0.3128544
	speed: 8.8304s/iter; left time: 76303.4864s
	iters: 1000, epoch: 2 | loss: 0.2712864
	speed: 8.8229s/iter; left time: 75356.5561s
Epoch: 2 cost time: 9324.203199625015
