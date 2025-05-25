from dataclasses import dataclass, field
import sys
from typing import List, Dict
import os

import torch
from dataclasses import dataclass, asdict, field
from torch_timeseries.nn.embedding import freq_map
from src.LDM4TS.prob.src.models.LDM4TS_PE import LDM4TS
from src.LDM4TS.prob.exp.prob_forecast import ProbForecastExp
from torchmetrics import MeanAbsoluteError, MeanSquaredError, MetricCollection
from tqdm import tqdm
from torch_timeseries.utils.model_stats import count_parameters
from torch_timeseries.utils.reproduce import reproducible
import time
import torch.multiprocessing as mp
import numpy as np
import torch.distributed as dist
import torch
from tqdm import tqdm
import concurrent.futures
from types import SimpleNamespace
import math


@dataclass
class LDM4TSParameters:
    beta_start: float = 0.0001
    beta_end: float = 0.5
    num_steps: int = 100
    timesteps: int = 100
    image_size: int = 64
    latent_dim: int = 256
    use_window_normalization: bool = True
    vis_ar_part: int = 0
    num_samples: int = 100
    label_len: int = None


@dataclass
class LDM4TSForecast(ProbForecastExp, LDM4TSParameters):
    model_type: str = "LDM4TS"
    
    def _init_model(self):
        if self.label_len is None:
            self.label_len = self.pred_len//2
            
        args_dict = {
            "seq_len": self.windows,
            "device": self.device,
            "pred_len": self.pred_len,
            "label_len": self.label_len,
            "features": 'M',
            "vis_ar_part": self.vis_ar_part,
            "num_vars": self.dataset.num_features,
            "freq": self.dataset.freq,
            "beta_start": self.beta_start,
            "beta_end": self.beta_end,
            "timesteps": self.timesteps,
            "image_size": self.image_size,
            "latent_dim": self.latent_dim,
            "use_window_normalization": self.use_window_normalization,
        }
        
        args = SimpleNamespace(**args_dict)
        self.model = LDM4TS(args)
        self.model = self.model.to(self.device)
    
    def _init_optimizer_and_scheduler(self):
        """Override parent class optimizer initialization method using compatible parameter approach"""
        # Use model's get_optimizer_compatible_parameters method to get compatible parameter list
        if hasattr(self.model, 'get_optimizer_compatible_parameters'):
            params = self.model.get_optimizer_compatible_parameters()
            print(f"Initialized optimizer with LDM4TS compatible parameters, parameter count: {len(params)}")
        else:
            params = self.model.parameters()
            
        self.model_optim = getattr(torch.optim, self.optimizer)(
            params, **self.optimizer_args
        )
        
        # Initialize learning rate scheduler (if needed)
        if hasattr(self, 'scheduler') and self.scheduler is not None:
            self.scheduler = getattr(
                torch.optim.lr_scheduler, self.scheduler
            )(optimizer=self.model_optim, **self.scheduler_args)

    def _train(self):
        with torch.enable_grad(), tqdm(total=len(self.train_loader.dataset)) as progress_bar:
            self.model.train()
            train_loss = []
            for i, (
                batch_x,
                batch_y,
                origin_x,
                origin_y,
                batch_x_date_enc,
                batch_y_date_enc,
            ) in enumerate(self.train_loader):
                origin_y = origin_y.to(self.device).float()
                batch_x = batch_x.to(self.device).float()
                batch_y = batch_y.to(self.device).float()
                batch_x_date_enc = batch_x_date_enc.to(self.device).float()
                batch_y_date_enc = batch_y_date_enc.to(self.device).float()
                self.model_optim.zero_grad()
                loss = self._process_train_batch(
                    batch_x, batch_y, batch_x_date_enc, batch_y_date_enc
                )
                if self.invtrans_loss:
                    pred = self.scaler.inverse_transform(pred)
                    true = origin_y
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.max_grad_norm
                )
                
                progress_bar.update(batch_x.size(0))
                
                train_loss.append(loss.item())
                progress_bar.set_postfix(
                    loss=loss.item(),
                    lr=self.model_optim.param_groups[0]["lr"],
                    epoch=self.current_epoch,
                    refresh=True,
                )
                self.model_optim.step()

            return train_loss

    def _process_train_batch(self, batch_x, batch_y, batch_x_date_enc, batch_y_mark):
        # inputs:
        # batch_x: (B, T, N)
        # batch_y: (B, O, N)
        # ouputs:
        # - loss
        
        loss = self.model.train_forward(batch_x, batch_x_date_enc, batch_y, batch_y_mark)
        return loss

    def _process_val_batch(self, batch_x, batch_y, batch_x_date_enc, batch_y_mark):
        # inputs:
        # batch_x: (B, T, N)
        # batch_y: (B, O, N)
        # ouputs:
        # - pred: (B, S, O, N) - shape for probabilistic forecasting
        # - label: (B, O, N)
        
        # Get sample count (use value from config or default)
        sample_count = getattr(self, "num_samples", 100)
        
        # Generate probabilistic forecasts
        samples = self.model(batch_x, batch_x_date_enc, batch_y, batch_y_mark, sample_count)
        
        # samples has shape [B, sample_times, pred_len, D]
        # Need to reshape to [B, pred_len, D, sample_times] for metrics
        samples = samples.permute(0, 2, 3, 1)
        
        # Ensure sample dimension is correct
        if samples.shape[3] != sample_count:
            print(f"Warning: Expected {sample_count} samples, but got {samples.shape[3]}. Adjusting...")
            # If sample count doesn't match, adjustment may be needed
            if samples.shape[3] < sample_count:
                # If too few samples, replicate existing samples
                repeat_times = math.ceil(sample_count / samples.shape[3])
                samples_repeated = samples.repeat(1, 1, 1, repeat_times)
                samples = samples_repeated[:, :, :, :sample_count]
            else:
                # If too many samples, take only needed amount
                samples = samples[:, :, :, :sample_count]
        
        assert (samples.shape[1], samples.shape[2], samples.shape[3]) == (
            self.pred_len, self.dataset.num_features, sample_count
        ), f"Expected shape ({self.pred_len}, {self.dataset.num_features}, {sample_count}), got {samples.shape[1:]}"
        
        return samples, batch_y 