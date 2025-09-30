import os
import torch
from models import Autoformer, Transformer, TimesNet, DLinear, FEDformer, \
    Informer, LightTS, Reformer, Pyraformer, PatchTST, ETSformer,\
    TiDE, TimeMixer,TimeMixerpp, TSMixer, SegRNN, TemporalFusionTransformer, TimeXer, TimeLLM, VisionTS, WPMixer, iTransformer
# from models.diffusion import ScoreGrad, CSDI, DiffusionTS, TimeGrad, TimeDiff, NsDiff, TMDM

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
            'TimeXer': TimeXer,
            'VisionTS': VisionTS,
            'WPMixer': WPMixer,
            'TimeMixer++': TimeMixerpp,
            'iTransformer': iTransformer,
 #           'ScoreGrad': ScoreGrad,
 #           'CSDI': CSDI,
 #           'DiffusionTS': DiffusionTS,
#            'TimeGrad': TimeGrad,
#            'TimeDiff': TimeDiff,
#            'NsDiff': NsDiff,
#            'TMDM': TMDM
        }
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