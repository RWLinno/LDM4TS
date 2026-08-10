from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate, visual
from utils.metrics import metric, CRPS, QICE, probabilistic_metrics

import torch
import torch.nn as nn
from torch import optim

import os
import json
import time
import warnings
import numpy as np
import matplotlib.pyplot as plt
from utils.dtw_metric import dtw, accelerated_dtw
from utils.augmentation import run_augmentation, run_augmentation_single
from accelerate import Accelerator
import pandas as pd
from tqdm import tqdm

warnings.filterwarnings('ignore')

class Exp_Probabilistic_Forecast(Exp_Basic):
    def __init__(self, args):
        super(Exp_Probabilistic_Forecast, self).__init__(args)
        
        # Ensure probabilistic forecasting is enabled
        self.model.prob_forecasting = True
        self.model.num_samples = args.num_samples if hasattr(args, 'num_samples') else 100
        self.model.uncertainty_method = args.uncertainty_method if hasattr(args, 'uncertainty_method') else 'diffusion'
        self.model.pred_noise_level = args.pred_noise_level if hasattr(args, 'pred_noise_level') else 0.05

    def _build_model(self):
        model = self.model_dict[self.args.model].Model(self.args).float()
        
        if self.args.use_multi_gpu and self.args.use_gpu:
            if hasattr(self.args, 'device_ids'):
                model = nn.DataParallel(model, device_ids=self.args.device_ids)
            else:
                model = nn.DataParallel(model)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self):
        criterion = nn.MSELoss()
        return criterion
    
    def get_acc(self):
        self.accelerator = Accelerator()
        self.device = self.accelerator.device
        self.model = self.model.to(self.device)

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                try:
                    torch.cuda.empty_cache()
                    
                    batch_x = batch_x.float().to(self.device)
                    batch_y = batch_y.float()

                    batch_x_mark = batch_x_mark.float().to(self.device)
                    batch_y_mark = batch_y_mark.float().to(self.device)

                    # decoder input
                    dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                    dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                    # encoder - decoder
                    if self.args.use_amp:
                        with torch.cuda.amp.autocast():
                            if self.args.output_attention:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                    else:
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                    f_dim = -1 if self.args.features == 'MS' else 0
                    outputs = outputs[:, -self.args.pred_len:, f_dim:]
                    batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                    pred = outputs.detach().cpu()
                    true = batch_y.detach().cpu()

                    loss = criterion(pred, true)

                    total_loss.append(loss)
                except RuntimeError as e:
                    print(f"Error in validation batch {i}: {e}")
                    continue
        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            self.model.train()
            epoch_time = time.time()
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                        f_dim = -1 if self.args.features == 'MS' else 0
                        outputs = outputs[:, -self.args.pred_len:, f_dim:]
                        batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                        loss = criterion(outputs, batch_y)
                        train_loss.append(loss.item())
                else:
                    if self.args.output_attention:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                    else:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                    f_dim = -1 if self.args.features == 'MS' else 0
                    outputs = outputs[:, -self.args.pred_len:, f_dim:]
                    batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                    loss = criterion(outputs, batch_y)
                    train_loss.append(loss.item())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    model_optim.step()

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            test_loss = self.vali(test_data, test_loader, criterion)

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss, test_loss))
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            adjust_learning_rate(model_optim, epoch + 1, self.args)

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))

        return self.model
        
    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')
        
        if isinstance(test_data, torch.utils.data.Subset):
            data_scaling = test_data.dataset.scale
        else:
            data_scaling = test_data.scale
        
        if test:
            print('Loading model')
            self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth')), strict=False)
        
        # Enable probabilistic mode
        self.model.prob_forecasting = True
        self.model.num_samples = self.args.num_samples
        self.model.uncertainty_method = self.args.uncertainty_method
        self.model.pred_noise_level = self.args.pred_noise_level
        
        folder_path = './test_results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        
        # Probabilistic metrics
        all_crps = []
        all_qice = []
        # R7.11 calibration diagnostics
        all_picp, all_mpiw, all_nll = [], [], []
        all_rel = {}
        
        # Point forecast metrics
        preds = []
        trues = []
        samples_list = []
        
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                
                # Generate probabilistic forecasts
                samples, outputs = self.model.predict_samples(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                
                # Process outputs for standard metrics
                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, :]
                samples = samples[:, -self.args.pred_len:, :, :]
                batch_y = batch_y[:, -self.args.pred_len:, :].to(self.device)
                
                # Move to CPU
                outputs = outputs.detach().cpu().numpy()
                samples = samples.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()
                
                # Inverse transform if enabled
                if data_scaling and self.args.inverse:
                    shape = outputs.shape
                    shape_samples = samples.shape
                    
                    if isinstance(test_data, torch.utils.data.Subset):
                        outputs = test_data.dataset.inverse_transform(outputs.reshape(shape[0] * shape[1], -1)).reshape(shape)
                        batch_y = test_data.dataset.inverse_transform(batch_y.reshape(shape[0] * shape[1], -1)).reshape(shape)
                        
                        # Reshape samples for inverse transform
                        samples_flat = samples.reshape(shape_samples[0] * shape_samples[1], shape_samples[2], shape_samples[3])
                        samples_flat = np.transpose(samples_flat, (0, 2, 1))  # [B*T, S, D]
                        samples_flat = samples_flat.reshape(shape_samples[0] * shape_samples[1] * shape_samples[3], -1)
                        samples_flat = test_data.dataset.inverse_transform(samples_flat)
                        samples_flat = samples_flat.reshape(shape_samples[0] * shape_samples[1], shape_samples[3], -1)
                        samples_flat = np.transpose(samples_flat, (0, 2, 1))  # [B*T, D, S]
                        samples = samples_flat.reshape(shape_samples)
                    else:
                        outputs = test_data.inverse_transform(outputs.reshape(shape[0] * shape[1], -1)).reshape(shape)
                        batch_y = test_data.inverse_transform(batch_y.reshape(shape[0] * shape[1], -1)).reshape(shape)
                        
                        # Reshape samples for inverse transform
                        samples_flat = samples.reshape(shape_samples[0] * shape_samples[1], shape_samples[2], shape_samples[3])
                        samples_flat = np.transpose(samples_flat, (0, 2, 1))  # [B*T, S, D]
                        samples_flat = samples_flat.reshape(shape_samples[0] * shape_samples[1] * shape_samples[3], -1)
                        samples_flat = test_data.inverse_transform(samples_flat)
                        samples_flat = samples_flat.reshape(shape_samples[0] * shape_samples[1], shape_samples[3], -1)
                        samples_flat = np.transpose(samples_flat, (0, 2, 1))  # [B*T, D, S]
                        samples = samples_flat.reshape(shape_samples)
        
                outputs = outputs[:, :, f_dim:]
                batch_y = batch_y[:, :, f_dim:]
                samples = samples[:, :, f_dim:, :]

                pred = outputs
                true = batch_y
                
                # Calculate probabilistic metrics
                for dim in range(samples.shape[2]):
                    # Extract samples and ground truth for current dimension
                    dim_samples = samples[:, :, dim, :]  # [B, pred_len, num_samples]
                    dim_true = true[:, :, dim]  # [B, pred_len]
                    
                    # Reshape to [batch*pred_len, num_samples] and [batch*pred_len]
                    dim_samples = dim_samples.reshape(-1, self.args.num_samples)
                    dim_true = dim_true.reshape(-1)
                    
                    # Compute metrics
                    dim_metrics = probabilistic_metrics(dim_samples, dim_true)
                    
                    all_crps.append(dim_metrics['crps'])
                    all_qice.append(dim_metrics['qice'])
                    # R7.11: also collect calibration diagnostics (coverage/width/NLL/reliability)
                    all_picp.append(dim_metrics.get('picp_90', float('nan')))
                    all_mpiw.append(dim_metrics.get('mpiw_90', float('nan')))
                    all_nll.append(dim_metrics.get('nll', float('nan')))
                    for lvl, emp in (dim_metrics.get('reliability') or {}).items():
                        all_rel.setdefault(lvl, []).append(emp)

                preds.append(pred)
                trues.append(true)
                samples_list.append(samples)
                
                # Visualize predictions with uncertainty
                if i % 20 == 0:
                    input = batch_x.detach().cpu().numpy()
                    if data_scaling and self.args.inverse:
                        shape = input.shape
                        if isinstance(test_data, torch.utils.data.Subset):
                            input = test_data.dataset.inverse_transform(input.reshape(shape[0] * shape[1], -1)).reshape(shape)
                        else:
                            input = test_data.inverse_transform(input.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    
                    # Create uncertainty plots
                    self._plot_probabilistic_forecast(
                        input[0, :, -1], 
                        true[0, :, -1], 
                        pred[0, :, -1],
                        samples[0, :, -1, :],
                        os.path.join(folder_path, f'prob_forecast_{i}.png')
                    )

        # Calculate average CRPS and QICE
        avg_crps = np.mean(all_crps)
        avg_qice = np.mean(all_qice)
        # R7.11: averaged calibration diagnostics
        avg_picp = float(np.nanmean(all_picp)) if all_picp else float('nan')
        avg_mpiw = float(np.nanmean(all_mpiw)) if all_mpiw else float('nan')
        avg_nll = float(np.nanmean(all_nll)) if all_nll else float('nan')
        avg_rel = {float(k): float(np.nanmean(v)) for k, v in sorted(all_rel.items())}
        
        # Process point forecast metrics (same as in original implementation)
        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        print('test shape:', preds.shape, trues.shape)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        print('test shape:', preds.shape, trues.shape)

        # result save
        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        
        # Calculate traditional metrics
        mae, mse, rmse, mape, mspe = metric(preds, trues)
        
        # Print and save results
        print('MSE: {:.4f}, MAE: {:.4f}, CRPS: {:.4f}, QICE: {:.4f}'.format(mse, mae, avg_crps, avg_qice))
        print('PICP90: {:.4f}, MPIW90: {:.4f}, NLL: {:.4f}'.format(avg_picp, avg_mpiw, avg_nll))
        print('RELIABILITY: ' + json.dumps(avg_rel))
        
        f = open("result_probabilistic_forecast.txt", 'a')
        f.write(setting + "  \n")
        f.write('MSE: {:.4f}, MAE: {:.4f}, CRPS: {:.4f}, QICE: {:.4f}'.format(mse, mae, avg_crps, avg_qice))
        f.write('\n')
        f.write('\n')
        f.close()

        # Save metrics and predictions
        np.save(folder_path + 'metrics.npy', np.array([mae, mse, rmse, mape, mspe, avg_crps, avg_qice]))
        np.save(folder_path + 'pred.npy', preds)
        np.save(folder_path + 'true.npy', trues)
        
        # Save a subset of the drawn samples (to reduce file size). NOTE: batches can have
        # different batch sizes (last batch), so we CONCATENATE along the batch axis instead
        # of np.stack, which required identical shapes and crashed every probabilistic run.
        try:
            n_s = samples.shape[-1]
            sample_indices = np.random.choice(n_s, min(20, n_s), replace=False)
            samples_subset = np.concatenate([s[:, :, :, sample_indices] for s in samples_list],
                                            axis=0)
            np.save(folder_path + 'samples.npy', samples_subset)
        except Exception as e:
            print(f"[warn] could not save sample subset: {e}")

        return avg_crps, avg_qice

    def _plot_probabilistic_forecast(self, history, true, pred, samples, save_path):
        """
        Create a visualization of the probabilistic forecast with uncertainty.
        
        Args:
            history: Historical data points
            true: True future values
            pred: Point prediction values
            samples: Samples from the predictive distribution
            save_path: Path to save the plot
        """
        plt.figure(figsize=(12, 6))
        
        # Handle NaN or Inf values
        history = np.nan_to_num(history, nan=0.0, posinf=None, neginf=None)
        true = np.nan_to_num(true, nan=0.0, posinf=None, neginf=None)
        pred = np.nan_to_num(pred, nan=0.0, posinf=None, neginf=None)
        samples = np.nan_to_num(samples, nan=0.0, posinf=None, neginf=None)
        
        # Clip extreme values (3 std from mean) to improve visualization
        def clip_extremes(data, factor=3.0):
            if len(data) == 0:
                return data
            mean, std = np.mean(data), np.std(data)
            if std == 0:
                return data
            min_val, max_val = mean - factor * std, mean + factor * std
            return np.clip(data, min_val, max_val)
        
        # Clip extreme values in samples
        flattened_samples = samples.flatten()
        if len(flattened_samples) > 0:
            samples = clip_extremes(samples)
            
        # Time indices
        history_len = len(history)
        pred_len = len(true)
        x_hist = np.arange(history_len)
        x_pred = np.arange(history_len, history_len + pred_len)
        
        # Calculate percentiles for confidence intervals
        percentiles = np.percentile(samples, [1, 5, 25, 50, 75, 95, 99], axis=-1)
        p01, p05, p25, p50, p75, p95, p99 = percentiles
        
        # Set consistent y-axis limits to improve comparability
        all_values = np.concatenate([history, true, pred, p50])
        y_min, y_max = np.min(all_values), np.max(all_values)
        y_range = y_max - y_min
        y_min -= 0.1 * y_range
        y_max += 0.1 * y_range
        
        # Add vertical separator between history and forecast
        plt.axvline(x=history_len-1, color='gray', linestyle='--', alpha=0.5)
        
        # Plot history with higher z-order to ensure it's on top
        plt.plot(x_hist, history, 'k-', label='Historical', linewidth=2, zorder=10)
        
        # Plot confidence intervals
        plt.fill_between(x_pred, p01, p99, color='lightblue', alpha=0.3, label='98% CI')
        plt.fill_between(x_pred, p05, p95, color='cornflowerblue', alpha=0.3, label='90% CI')
        plt.fill_between(x_pred, p25, p75, color='royalblue', alpha=0.3, label='50% CI')
        
        # Plot median prediction from samples
        plt.plot(x_pred, p50, 'b-', label='Median Forecast', linewidth=2)
        
        # Plot point forecast
        plt.plot(x_pred, pred, 'r--', label='Point Forecast', linewidth=1.5)
        
        # Plot ground truth
        plt.plot(x_pred, true, 'g-', label='Ground Truth', linewidth=2)
        
        # Add some sample trajectories (5 random ones)
        if samples.shape[-1] >= 5:
            sample_indices = np.random.choice(samples.shape[-1], 5, replace=False)
            for i, idx in enumerate(sample_indices):
                if i == 0:
                    plt.plot(x_pred, samples[..., idx], 'gray', alpha=0.3, linewidth=0.5, label='Sample Paths')
                else:
                    plt.plot(x_pred, samples[..., idx], 'gray', alpha=0.3, linewidth=0.5)
        
        # Improve plot aesthetics
        plt.grid(True, alpha=0.3)
        plt.legend(loc='best', frameon=True, fancybox=True, framealpha=0.7, fontsize=10)
        plt.title('Probabilistic Forecast with Uncertainty Quantification', fontsize=14)
        plt.xlabel('Time Steps', fontsize=12)
        plt.ylabel('Value', fontsize=12)
        
        # Set y-axis limits
        plt.ylim(y_min, y_max)
        
        # Add text annotation with metrics
        mae = np.mean(np.abs(true - pred))
        rmse = np.sqrt(np.mean((true - pred)**2))
        mape = np.mean(np.abs((true - pred) / (np.abs(true) + 1e-5))) * 100
        
        # Calculate CRPS (simplified version)
        crps_vals = []
        for i, t_val in enumerate(true):
            forecast_i = samples[i]
            sort_forecast = np.sort(forecast_i)
            n = len(sort_forecast)
            crps_i = np.sum(np.abs(sort_forecast - t_val)) / n
            crps_vals.append(crps_i)
        crps = np.mean(crps_vals)
        
        metrics_text = f'MAE: {mae:.4f}\nRMSE: {rmse:.4f}\nMAPE: {mape:.2f}%\nCRPS: {crps:.4f}'
        plt.annotate(metrics_text, xy=(0.02, 0.02), xycoords='axes fraction', 
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8),
                    fontsize=9)
        
        # Ensure the directory exists
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        # Save the plot with high resolution
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    def predict(self, setting, load=False):
        """
        Generate probabilistic predictions for future time steps
        
        Args:
            setting: Experiment setting
            load: Whether to load model
            
        Returns:
            Samples from predictive distribution and point prediction
        """
        pred_data, pred_loader = self._get_data(flag='pred')
        
        if load:
            path = os.path.join(self.args.checkpoints, setting)
            best_model_path = path + '/' + 'checkpoint.pth'
            self.model.load_state_dict(torch.load(best_model_path))
        
        # Enable probabilistic forecasting
        self.model.prob_forecasting = True
        self.model.num_samples = self.args.num_samples
        self.model.uncertainty_method = self.args.uncertainty_method
        self.model.pred_noise_level = self.args.pred_noise_level
        
        self.model.eval()
        
        preds = []
        samples_list = []
        
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(pred_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                
                # decoder input
                dec_inp = torch.zeros([batch_y.shape[0], self.args.pred_len, batch_y.shape[2]]).float().to(self.device)
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :].float().to(self.device), dec_inp], dim=1)
                
                # Get probabilistic prediction
                samples, outputs = self.model.predict_samples(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                
                # Process outputs (F dimension)
                f_dim = -1 if self.args.features == 'MS' else 0
                samples = samples[:, -self.args.pred_len:, f_dim:, :]
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                
                samples = samples.detach().cpu().numpy()
                outputs = outputs.detach().cpu().numpy()
                
                preds.append(outputs)
                samples_list.append(samples)
        
        preds = np.concatenate(preds, axis=0)
        samples = np.concatenate(samples_list, axis=0)
        
        # Inverse transform if needed
        if pred_data.scale:
            # Same inverse transform logic as in test method would be applied here
            # But simplified for brevity
            pass
        
        # Save predictions
        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
            
        np.save(folder_path + 'pred_probabilistic.npy', preds)
        np.save(folder_path + 'pred_samples.npy', samples)
        
        return samples, preds 

    def test_probabilistic(self, setting, test=0):
        """
        Test the model with probabilistic forecasting
        """
        test_data, test_loader = self._get_data(flag='test')
        
        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth')), strict=False)

        # Ensure probabilistic forecasting is enabled
        self.model.prob_forecasting = True
        self.model.num_samples = self.args.num_samples if hasattr(self.args, 'num_samples') else 100
        self.model.uncertainty_method = self.args.uncertainty_method if hasattr(self.args, 'uncertainty_method') else 'diffusion'
        self.model.pred_noise_level = self.args.pred_noise_level if hasattr(self.args, 'pred_noise_level') else 0.05
        
        print(f"Probabilistic forecast enabled: method={self.model.uncertainty_method}, samples={self.model.num_samples}")
        
        # Folder for saving results
        folder_path = './prob_results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
            
        # Folder for visualizations
        vis_folder = os.path.join(folder_path, 'visualizations')
        if not os.path.exists(vis_folder):
            os.makedirs(vis_folder)
        
        # Collect results by dimension/variable
        metrics_by_dim = {}
        all_metrics = {
            'crps': [], 'qice': [], 'mae': [], 'rmse': [], 
            'coverage_50': [], 'coverage_90': [], 'sharpness': []
        }
        
        # Store samples, predictions and true values for selected examples
        visualization_examples = []
        
        print(f"Starting probabilistic testing with {self.model.uncertainty_method} method ({self.model.num_samples} samples)...")
        
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(tqdm(test_loader)):
                # Prepare data
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                
                # Generate predictions with samples
                # Returns [B, pred_len, D, num_samples], [B, pred_len, D]
                try:
                    print(f"Batch {i}: Processing with shape {batch_x.shape}") if i == 0 else None
                    samples, pred = self.model.predict_samples(batch_x, batch_x_mark, None, None)
                    
                    # Get ground truth
                    f_dim = -1 if self.args.features == 'MS' else 0
                    true = batch_y[:, -self.args.pred_len:, f_dim:].cpu().numpy()
                    samples = samples.cpu().numpy()
                    pred = pred.cpu().numpy()
                    
                    # If inverse transform is enabled, apply it
                    if self.args.inverse and (
                        (isinstance(test_data, torch.utils.data.Subset) and hasattr(test_data.dataset, 'inverse_transform')) or
                        (hasattr(test_data, 'inverse_transform'))
                    ):
                        # Handle both Subset and direct dataset cases
                        dataset = test_data.dataset if isinstance(test_data, torch.utils.data.Subset) else test_data
                        
                        # Reshape for inverse transform
                        b, t, d, s = samples.shape
                        samples_reshaped = samples.reshape(b * t, d, s)
                        
                        # Apply inverse transform to each sample batch
                        for sample_idx in range(0, s, 5):  # Process in batches of 5 to avoid memory issues
                            end_idx = min(sample_idx + 5, s)
                            sample_batch = samples_reshaped[:, :, sample_idx:end_idx]
                            sample_batch_flat = sample_batch.reshape(-1, d)
                            sample_batch_inv = dataset.inverse_transform(sample_batch_flat)
                            sample_batch_inv = sample_batch_inv.reshape(b * t, d, end_idx - sample_idx)
                            samples_reshaped[:, :, sample_idx:end_idx] = sample_batch_inv
                        
                        # Reshape back
                        samples = samples_reshaped.reshape(b, t, d, s)
                        
                        # Also transform ground truth and point prediction
                        shape_true = true.shape
                        shape_pred = pred.shape
                        true = dataset.inverse_transform(true.reshape(shape_true[0] * shape_true[1], -1)).reshape(shape_true)
                        pred = dataset.inverse_transform(pred.reshape(shape_pred[0] * shape_pred[1], -1)).reshape(shape_pred)
                    
                    # Save a few examples for visualization
                    if i % 20 == 0 and len(visualization_examples) < 5:
                        for b_idx in range(min(2, batch_x.shape[0])):
                            history_idx = -1 if batch_x.shape[-1] == 1 else 0
                            visualization_examples.append({
                                'x': batch_x[b_idx, :, history_idx].cpu().numpy(),
                                'y_true': true[b_idx, :, history_idx],
                                'y_pred': pred[b_idx, :, history_idx],
                                'samples': samples[b_idx, :, history_idx, :]
                            })
                    
                    # Evaluate each dimension separately
                    for dim in range(samples.shape[2]):
                        # Compute metrics for current dimension
                        dim_metrics = self._compute_probabilistic_metrics(
                            samples[:, :, dim, :], true[:, :, dim], pred[:, :, dim]
                        )
                        
                        # Store by dimension
                        if dim not in metrics_by_dim:
                            metrics_by_dim[dim] = {k: [] for k in dim_metrics.keys()}
                        
                        for k, v in dim_metrics.items():
                            metrics_by_dim[dim][k].append(v)
                            all_metrics[k].append(v)
                
                except Exception as e:
                    print(f"Error processing batch {i}: {e}")
                    import traceback
                    traceback.print_exc()
                    continue
        
        # Create visualizations for selected examples
        for i, example in enumerate(visualization_examples):
            vis_path = os.path.join(vis_folder, f'example_{i}_pred{self.args.pred_len}.png')
            self._plot_probabilistic_forecast(
                example['x'], example['y_true'], example['y_pred'], example['samples'], vis_path
            )
        
        # Calculate average metrics
        avg_metrics = {k: np.mean(v) for k, v in all_metrics.items() if len(v) > 0}
        per_dim_metrics = {dim: {k: np.mean(v) for k, v in metrics.items() if len(v) > 0} 
                          for dim, metrics in metrics_by_dim.items()}
        
        print("\n" + "="*50)
        print(f"Dataset: {self.args.data}, Prediction Length: {self.args.pred_len}")
        print(f"Uncertainty Method: {self.model.uncertainty_method}, Samples: {self.model.num_samples}")
        print("-"*50)
        print(f"Overall Metrics:")
        print(f"  CRPS: {avg_metrics.get('crps', float('nan')):.4f}")
        print(f"  QICE: {avg_metrics.get('qice', float('nan')):.4f}")
        print(f"  MAE: {avg_metrics.get('mae', float('nan')):.4f}")
        print(f"  RMSE: {avg_metrics.get('rmse', float('nan')):.4f}")
        print(f"  50% Coverage: {avg_metrics.get('coverage_50', float('nan')):.1f}%")
        print(f"  90% Coverage: {avg_metrics.get('coverage_90', float('nan')):.1f}%")
        print(f"  Sharpness: {avg_metrics.get('sharpness', float('nan')):.4f}")
        print("="*50)
        
        # Save detailed results to JSON
        import json
        results = {
            'dataset': self.args.data,
            'pred_len': self.args.pred_len,
            'method': self.model.uncertainty_method,
            'num_samples': self.model.num_samples,
            'overall_metrics': avg_metrics,
            'per_dimension_metrics': {f'dim_{k}': v for k, v in per_dim_metrics.items()}
        }
        
        with open(os.path.join(folder_path, 'detailed_metrics.json'), 'w') as f:
            json.dump(results, f, indent=2)
        
        # Save to CSV for easier comparison
        results_dir = self.args.output_dir if hasattr(self.args, 'output_dir') else './results/prob_metrics/'
        os.makedirs(results_dir, exist_ok=True)
        
        result_file = os.path.join(
            results_dir,
            f"{self.args.data}_{self.args.pred_len}_{self.model.uncertainty_method}_results.csv"
        )
        
        # Check if file exists, append if it does, create new file otherwise
        try:
            df = pd.read_csv(result_file)
        except FileNotFoundError:
            df = pd.DataFrame(columns=[
                'model', 'data', 'pred_len', 'uncertainty_method', 'num_samples',
                'crps', 'qice', 'mae', 'rmse', 'coverage_50', 'coverage_90', 
                'sharpness', 'seed'
            ])
        
        # Add new result row
        new_row = {
            'model': self.args.model,
            'data': self.args.data,
            'pred_len': self.args.pred_len,
            'uncertainty_method': self.model.uncertainty_method,
            'num_samples': self.model.num_samples,
            'crps': avg_metrics.get('crps', float('nan')),
            'qice': avg_metrics.get('qice', float('nan')),
            'mae': avg_metrics.get('mae', float('nan')),
            'rmse': avg_metrics.get('rmse', float('nan')),
            'coverage_50': avg_metrics.get('coverage_50', float('nan')),
            'coverage_90': avg_metrics.get('coverage_90', float('nan')),
            'sharpness': avg_metrics.get('sharpness', float('nan')),
            'seed': self.args.seed if hasattr(self.args, 'seed') else 1
        }
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        
        # Save CSV
        df.to_csv(result_file, index=False)
        print(f"Results saved to: {result_file}")
        
        return avg_metrics.get('crps', float('nan')), avg_metrics.get('qice', float('nan'))

    def _compute_probabilistic_metrics(self, samples, true, pred):
        """
        Compute comprehensive probabilistic forecast metrics
        
        Args:
            samples: Predicted samples [batch, horizon, num_samples]
            true: Ground truth [batch, horizon]
            pred: Point prediction [batch, horizon]
            
        Returns:
            Dictionary of metrics
        """
        # Reshape to [batch*horizon, num_samples] and [batch*horizon]
        samples_flat = samples.reshape(-1, samples.shape[-1])
        true_flat = true.reshape(-1)
        pred_flat = pred.reshape(-1)
        
        # Remove NaN rows
        valid_idx = ~np.isnan(true_flat)
        if np.sum(valid_idx) == 0:
            return {
                'crps': np.nan, 'qice': np.nan, 'mae': np.nan, 'rmse': np.nan,
                'coverage_50': np.nan, 'coverage_90': np.nan, 'sharpness': np.nan
            }
            
        samples_flat = samples_flat[valid_idx]
        true_flat = true_flat[valid_idx]
        pred_flat = pred_flat[valid_idx]
        
        # Point forecast metrics
        mae = np.mean(np.abs(true_flat - pred_flat))
        rmse = np.sqrt(np.mean((true_flat - pred_flat) ** 2))
        
        # Probabilistic metrics
        # 1. Compute CRPS (Continuous Ranked Probability Score)
        crps_vals = []
        for i, t_val in enumerate(true_flat):
            forecast_i = samples_flat[i]
            sort_forecast = np.sort(forecast_i)
            n = len(sort_forecast)
            crps_i = np.sum(np.abs(sort_forecast - t_val)) / n
            crps_vals.append(crps_i)
        crps = np.mean(crps_vals)
        
        # 2. Calculate quantile-based metrics (QICE)
        # Define quantiles
        quantiles = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        q_losses = []
        
        for q in quantiles:
            # Calculate quantile predictions
            q_pred = np.quantile(samples_flat, q, axis=1)
            
            # Calculate quantile loss
            errors = true_flat - q_pred
            q_loss = np.mean(np.maximum(q * errors, (q - 1) * errors))
            q_losses.append(q_loss)
            
        qice = np.mean(q_losses)
        
        # 3. Coverage (should be close to nominal levels)
        # Calculate 50% and 90% prediction intervals
        lower_50, upper_50 = np.percentile(samples_flat, [25, 75], axis=1)
        lower_90, upper_90 = np.percentile(samples_flat, [5, 95], axis=1)
        
        # Calculate coverage
        coverage_50 = 100 * np.mean((true_flat >= lower_50) & (true_flat <= upper_50))
        coverage_90 = 100 * np.mean((true_flat >= lower_90) & (true_flat <= upper_90))
        
        # 4. Sharpness - average width of prediction intervals
        sharpness = np.mean(upper_90 - lower_90)
        
        return {
            'crps': crps,
            'qice': qice,
            'mae': mae,
            'rmse': rmse,
            'coverage_50': coverage_50,
            'coverage_90': coverage_90,
            'sharpness': sharpness
        } 