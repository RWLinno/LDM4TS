import argparse
import os
import torch
from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from exp.exp_few_shot_forecasting import Exp_Few_Shot_Forecast
from exp.exp_zero_shot_forecasting import Exp_Zero_Shot_Forecast
from exp.exp_imputation import Exp_Imputation
from exp.exp_short_term_forecasting import Exp_Short_Term_Forecast
from exp.exp_anomaly_detection import Exp_Anomaly_Detection
from exp.exp_classification import Exp_Classification
from exp.exp_probabilistic_forecasting import Exp_Probabilistic_Forecast
from utils.print_args import print_args
from utils.tools import load_content
import random
import numpy as np
from accelerate import Accelerator

def set_seed(seed, deterministic=False):
    """Seed every RNG that affects initialisation, shuffling and training.

    Before this fix a module-level constant (2024) seeded random/torch/numpy and --seed was
    consumed only by utils/augmentation.py, which is inactive when augmentation_ratio == 0.
    Passing a different --seed therefore produced no change in behaviour.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        # Reproducibility over throughput: fixed algorithm choice, no autotuning.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except (AttributeError, TypeError):
            pass


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='LDM4TS')

    # basic config
    parser.add_argument('--task_name', type=str, required=True, default='long_term_forecast',
                        help='task name, options:[long_term_forecast, short_term_forecast, imputation, classification, anomaly_detection, probabilistic_forecast]')
    parser.add_argument('--is_training', type=int, required=True, default=1, help='status')
    parser.add_argument('--model_id', type=str, required=True, default='test', help='model id')
    parser.add_argument('--model', type=str, required=True, default='Autoformer',
                        help='model name, options: [Autoformer, Transformer, TimesNet]')
    
    # data loader
    parser.add_argument('--data', type=str, required=True, default='ETTm1', help='dataset type')
    parser.add_argument('--root_path', type=str, default='./data/ETT/', help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file')
    parser.add_argument('--features', type=str, default='M',
                        help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
    parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')

    # zero-shot forecasting
    parser.add_argument('--target_data', type=str, default='ETTh2', help='target dataset type')
    parser.add_argument('--target_root_path', type=str, default='./data/ETT/', help='root path of the target data file')
    parser.add_argument('--target_data_path', type=str, default='ETTh2.csv', help='target data file')

    # few-shot forecasting
    parser.add_argument('--percent', type=float, default=1, help='proportion of in-distribution downstream dataset')

    # forecasting task
    parser.add_argument('--seq_len', type=int, default=96, help='input sequence length') # ablation
    parser.add_argument('--label_len', type=int, default=48, help='start token length')
    parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
    parser.add_argument('--seasonal_patterns', type=str, default='Monthly', help='subset for M4')
    parser.add_argument('--inverse', action='store_true', help='inverse output data', default=False)

    # inputation task
    parser.add_argument('--mask_rate', type=float, default=0.25, help='mask ratio')

    # anomaly detection task
    parser.add_argument('--anomaly_ratio', type=float, default=0.25, help='prior anomaly ratio (%)')

    # probabilistic forecasting task
    parser.add_argument('--uncertainty_method', type=str, default='diffusion', help='uncertainty estimation method (diffusion, dropout, ensemble)')
    parser.add_argument('--num_samples', type=int, default=100, help='number of samples for probabilistic forecasting')
    parser.add_argument('--pred_noise_level', type=float, default=0.0, help='noise level to add during prediction for uncertainty quantification')

    # model define
    #parser.add_argument('--grayscale', default=True, help="grayscale")
    parser.add_argument('--freeze_ldm', default=True, help="freeze ldm")
    parser.add_argument('--save_images', default=False, action="store_true", help="save image")
    parser.add_argument('--use_ddim', default=True, help="use ddim get fast, but we do most expr. without it.")
    parser.add_argument('--inference_steps', type=int, default=50, help='inference steps')
    parser.add_argument('--patch_size', type=int, default=16, help='patch size')
    parser.add_argument('--beta_start', type=float, default=0.00085, help='beta start')
    parser.add_argument('--beta_end', type=float, default=0.012, help='beta end')
    parser.add_argument('--num_timesteps', type=int, default=300, help='training time step of diffusion')

    parser.add_argument('--image_size', type=int, default=64, help='image size') # ablation
    parser.add_argument('--unet_layers', type=int, default=1, help='number of layers in unet') # ablation
    parser.add_argument('--d_ldm', type=int, default=256, help='hidden dimension of ldm') # ablation
    parser.add_argument('--d_fusion', type=int, default=256, help='hidden dimension of ldm') # ablation
    parser.add_argument('--d_model', type=int, default=128, help='dimension of model') # ablation
    
    parser.add_argument('--output_type', type=str, default='full', help='output type using for ablation study')
    parser.add_argument('--use_quantile_head', type=int, default=0, help='enable learned quantile head + pinball loss (D5.1, R3.2/R7.11)')
    parser.add_argument('--lambda_quantile', type=float, default=1.0, help='weight of the pinball loss')
    parser.add_argument('--vae_mode', type=str, default='frozen', help='VAE control (P0.3): frozen|trainable|ts_ae|direct')
    parser.add_argument('--tc_mode', type=str, default='bert', help='text-conditioning control (P0.4): bert|numeric_text|numeric_mlp|none')
    parser.add_argument('--expand', type=int, default=2, help='expansion factor for Mamba')
    parser.add_argument('--d_conv', type=int, default=4, help='conv kernel size for Mamba')
    parser.add_argument('--top_k', type=int, default=5, help='for TimesBlock')
    parser.add_argument('--num_kernels', type=int, default=6, help='for Inception')
    parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
    parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=7, help='output size')
    parser.add_argument('--n_heads', type=int, default=2, help='num of heads')
    parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
    parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
    parser.add_argument('--d_ff', type=int, default=768, help='dimension of fcn') # for each llm
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor', type=int, default=1, help='attn factor')
    parser.add_argument('--distil', action='store_false',
                        help='whether to use distilling in encoder, using this argument means not using distilling',
                        default=True)
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--output_attention', action='store_true', help='whether to output attention in ecoder')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--channel_independence', type=int, default=1,
                        help='0: channel dependence 1: channel independence for FreTS model')
    parser.add_argument('--decomp_method', type=str, default='moving_avg',
                        help='method of series decompsition, only support moving_avg or dft_decomp')
    parser.add_argument('--use_norm', type=int, default=1, help='whether to use normalize; True 1 False 0')
    parser.add_argument('--down_sampling_layers', type=int, default=0, help='num of down sampling layers')
    parser.add_argument('--down_sampling_window', type=int, default=1, help='down sampling window size')
    parser.add_argument('--down_sampling_method', type=str, default=None,
                        help='down sampling method, only support avg, max, conv')
    parser.add_argument('--seg_len', type=int, default=48,
                        help='the length of segmen-wise iteration of SegRNN')
    
    # optimization
    parser.add_argument('--num_workers', type=int, default=12, help='data loader num workers')
    parser.add_argument('--itr', type=int, default=1, help='experiments times')
    parser.add_argument('--train_epochs', type=int, default=10, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size of train input data')
    parser.add_argument('--patience', type=int, default=3, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='optimizer learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.0001, help='weight decay')
    parser.add_argument('--des', type=str, default='test', help='exp description')
    parser.add_argument('--loss', type=str, default='MSE', help='loss function')
    parser.add_argument('--lradj', type=str, default='type1', help='adjust learning rate')
    parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)

    # GPU
    parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')

    # de-stationary projector params
    parser.add_argument('--p_hidden_dims', type=int, nargs='+', default=[128, 128],
                        help='hidden layer dimensions of projector (List)')
    parser.add_argument('--p_hidden_layers', type=int, default=2, help='number of hidden layers in projector')

    # metrics (dtw)
    parser.add_argument('--use_dtw', type=bool, default=False, 
                        help='the controller of using dtw metric (dtw is time consuming, not suggested unless necessary)')
    
    # Augmentation
    parser.add_argument('--augmentation_ratio', type=int, default=0, help="How many times to augment")
    parser.add_argument('--seed', type=int, default=2024, help="Randomization seed")
    parser.add_argument('--deterministic', action='store_true',
                        help='cuDNN-deterministic mode: reproducible at some throughput cost')
    parser.add_argument('--jitter', default=False, action="store_true", help="Jitter preset augmentation")
    parser.add_argument('--scaling', default=False, action="store_true", help="Scaling preset augmentation")
    parser.add_argument('--permutation', default=False, action="store_true", help="Equal Length Permutation preset augmentation")
    parser.add_argument('--randompermutation', default=False, action="store_true", help="Random Length Permutation preset augmentation")
    parser.add_argument('--magwarp', default=False, action="store_true", help="Magnitude warp preset augmentation")
    parser.add_argument('--timewarp', default=False, action="store_true", help="Time warp preset augmentation")
    parser.add_argument('--windowslice', default=False, action="store_true", help="Window slice preset augmentation")
    parser.add_argument('--windowwarp', default=False, action="store_true", help="Window warp preset augmentation")
    parser.add_argument('--rotation', default=False, action="store_true", help="Rotation preset augmentation")
    parser.add_argument('--spawner', default=False, action="store_true", help="SPAWNER preset augmentation")
    parser.add_argument('--dtwwarp', default=False, action="store_true", help="DTW warp preset augmentation")
    parser.add_argument('--shapedtwwarp', default=False, action="store_true", help="Shape DTW warp preset augmentation")
    parser.add_argument('--wdba', default=False, action="store_true", help="Weighted DBA preset augmentation")
    parser.add_argument('--discdtw', default=False, action="store_true", help="Discrimitive DTW warp preset augmentation")
    parser.add_argument('--discsdtw', default=False, action="store_true", help="Discrimitive shapeDTW warp preset augmentation")
    parser.add_argument('--extra_tag', type=str, default="", help="Anything extra")

    parser.add_argument('--stride', type=int, default=8, help='stride')
    parser.add_argument('--padding', type=int, default=8, help='padding')
    parser.add_argument('--patch_len', type=int, default=16, help='patch length')
    parser.add_argument('--prompt_domain', type=int, default=0, help='')

    parser.add_argument('--periodicity', type=int, default=96)
    parser.add_argument('--interpolation', type=str, default='bilinear')
    parser.add_argument('--norm_const', type=float, default=0.4)
    parser.add_argument('--align_const', type=float, default=0.4)

    parser.add_argument('--wo_ts', type=int, default=0, help='without/with Time Series Data 1/0')

    args = parser.parse_args()
    args.use_gpu = True if torch.cuda.is_available() else False

    # Seed before any model/dataloader is constructed, so --seed reaches initialisation.
    set_seed(args.seed, deterministic=args.deterministic)
    print(f"Seeded all RNGs with --seed {args.seed} "
          f"(cudnn deterministic={bool(args.deterministic)})")

    print(torch.cuda.is_available())

    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        device_ids = args.devices.split(',')
        args.device_ids = [int(id_) for id_ in device_ids]
        args.gpu = args.device_ids[0]

    
    args.content = load_content(args)

    print('Args in experiment:')
    print_args(args)

    if args.task_name == 'long_term_forecast':
        Exp = Exp_Long_Term_Forecast
    elif args.task_name == 'short_term_forecast':
        Exp = Exp_Short_Term_Forecast
    elif args.task_name == 'imputation':
        Exp = Exp_Imputation
    elif args.task_name == 'anomaly_detection':
        Exp = Exp_Anomaly_Detection
    elif args.task_name == 'classification':
        Exp = Exp_Classification
    elif args.task_name == 'zero_shot_forecast':
        Exp = Exp_Zero_Shot_Forecast
    elif args.task_name == 'few_shot_forecast':
        Exp = Exp_Few_Shot_Forecast
    elif args.task_name == 'probabilistic_forecast':
        Exp = Exp_Probabilistic_Forecast
        print("Using model_prob.py for probabilistic forecasting")
    else:
        Exp = Exp_Long_Term_Forecast

    accelerator = Accelerator()
    if args.use_amp and not args.deterministic:
        torch.backends.cudnn.benchmark = True
    # if torch.cuda.device_count() > 1:
    #     args.use_multi_gpu = True

    if args.is_training:
        for ii in range(args.itr):
            exp = Exp(args)  # set experiments
            setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_df{}_fs{}_{}'.format(
                args.task_name,
                args.model_id,
                args.model,
                args.data,
                args.features,
                args.seq_len,
                args.label_len,
                args.pred_len,
                args.d_model,
                args.d_fusion,
                args.percent,
                ii)

            print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
            exp.train(setting)

            print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            exp.test(setting)
            torch.cuda.empty_cache()
    else:
        ii = 0
        setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_df{}_fs{}_{}'.format(
            args.task_name,
            args.model_id,
            args.model,
            args.data,
            args.features,
            args.seq_len,
            args.label_len,
            args.pred_len,
            args.d_model,
            args.d_fusion,
            args.percent,
            ii)

        exp = Exp(args)  # set experiments
        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        exp.test(setting, test=1)
        torch.cuda.empty_cache()