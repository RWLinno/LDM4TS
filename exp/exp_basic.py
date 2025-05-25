import os
import torch
from models import Autoformer, Transformer, TimesNet, DLinear, FEDformer, \
    Informer, LightTS, Reformer, Pyraformer, PatchTST, ETSformer,\
    TiDE, TimeMixer, TSMixer, SegRNN, TemporalFusionTransformer, TimeXer, TimeLLM

from models.Diffusion_based import ScoreGrad, CSDI, DiffusionTS

class Exp_Basic(object):
    def __init__(self, args):
        self.args = args
        self.model_dict = {
            'TimeLLM': TimeLLM,
            'TimesNet': TimesNet,
            'Autoformer': Autoformer,
            'Transformer': Transformer,
            'DLinear': DLinear,
            'ETSformer': ETSformer,
            'FEDformer': FEDformer,
            'Informer': Informer,
            'LightTS': LightTS,
            'Reformer': Reformer,
            'PatchTST': PatchTST,
            'Pyraformer': Pyraformer,
            'TiDE': TiDE,
            'TimeMixer': TimeMixer,
            'TSMixer': TSMixer,
            'SegRNN': SegRNN,
            'TemporalFusionTransformer': TemporalFusionTransformer,
            'TimeXer': TimeXer
        }
        if args.model == 'ScoreGrad':
            from models.Diffusion_based import ScoreGrad
            self.model_dict['ScoreGrad'] = ScoreGrad
        if args.model == 'CSDI':
            from models.Diffusion_based import CSDI
            self.model_dict['CSDI'] = CSDI
        if args.model == 'DiffusionTS':
            from models.Diffusion_based import DiffusionTS
            self.model_dict['DiffusionTS'] = DiffusionTS
        if args.model == 'TimeGrad':
            from models import TimeGrad
            self.model_dict['TimeGrad'] = TimeGrad
        if args.model == 'Mamba':
            print('Please make sure you have successfully installed mamba_ssm')
            from models import Mamba
            self.model_dict['Mamba'] = Mamba
        if args.model == 'LDM4TS':
            from src.LDM4TS import model as LDM4TS
            self.model_dict['LDM4TS'] = LDM4TS
        if args.model == 'LDM4TS_prob':
            from src.LDM4TS import model_prob as LDM4TS_prob
            self.model_dict['LDM4TS_prob'] = LDM4TS_prob

        self.device = self._acquire_device()
        self.model = self._build_model().to(self.device)
        
        self._log_model_parameters()
        
        
    def _log_model_parameters(self):
        """
        打印模型参数。
        """
        def count_learnable_parameters(model):
            return sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        def count_total_parameters(model):
            return sum(p.numel() for p in model.parameters())

        learable_params = count_learnable_parameters(self.model)
        total_params = count_total_parameters(self.model)
        print(f"Learnable model parameters: {learable_params:,}")
        print(f"Total model parameters: {total_params:,}")
        

    def _build_model(self):
        raise NotImplementedError
        return None

    def _acquire_device(self):
        if self.args.use_gpu:
            device = torch.device('cuda:{}'.format(self.args.gpu))
            print('Use GPU: cuda:{}'.format(self.args.gpu))
        else:
            device = torch.device('cpu')
            print('Use CPU')
        return device

    def _get_data(self):
        pass

    def vali(self):
        pass

    def train(self):
        pass

    def test(self):
        pass
