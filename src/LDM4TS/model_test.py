'''
Version: 5.9
Time Series Encoding Method Timing:
  seg: 0.0511 seconds
  rp: 0.0754 seconds
  gaf: 0.9641 seconds
  stft: 2.3309 seconds
  wavelet: 3.3911 seconds
Method seg execution time: 0.0176 seconds
Method gaf execution time: 0.9212 seconds
Method rp execution time: 0.0063 seconds
Method stft execution time: 2.2014 seconds
Method wavelet execution time: 3.3793 seconds
'''

import os
import sys
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.fft import rfft
from torchvision.transforms import Resize
from PIL import Image
import einops
import inspect
import time
import torch.cuda as cuda
from contextlib import contextmanager

from layers.models_mae import *
from layers.Embed import DataEmbedding
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from .tools import *

from transformers import BertModel, BertTokenizer
from diffusers import StableDiffusionPipeline, AutoencoderKL, UNet2DConditionModel
from diffusers import DDPMScheduler, DDIMScheduler, DPMSolverMultistepScheduler

class Transpose(nn.Module):
    def __init__(self, *dims, contiguous=False): 
        super().__init__()
        self.dims, self.contiguous = dims, contiguous

    def forward(self, x):
        if self.contiguous: 
            return x.transpose(*self.dims).contiguous()
        else: 
            return x.transpose(*self.dims)

class TimeSeriesPixelEncoder(nn.Module):
    def __init__(self, config):
        super(TimeSeriesPixelEncoder, self).__init__()
        self.image_size = config.image_size
        self.periodicity = config.periodicity
        self.interpolation = config.interpolation
        self.save_debug_images = getattr(config, 'save_debug_images', False)

        self.gaf_method = getattr(config, 'gaf_method', 'summation')  # 'summation' or 'difference'
        self.rp_threshold = getattr(config, 'rp_threshold', 'point')
        self.rp_percentage = getattr(config, 'rp_percentage', 10)
        self.rp_dimension = getattr(config, 'rp_dimension', 1)
        self.rp_time_delay = getattr(config, 'rp_time_delay', 1)
        
        # STFT parameters
        self.stft_window_size = getattr(config, 'stft_window_size', 128)
        self.stft_hop_length = getattr(config, 'stft_hop_length', 32)
        
        # Wavelet parameters
        self.wavelet_type = getattr(config, 'wavelet_type', 'morl')
        self.use_log_scale = getattr(config, 'use_log_scale', True)
        
        # For mel filterbank
        self.use_mel = getattr(config, 'use_mel', False)
        self.num_filters = getattr(config, 'num_filters', 10)
        
        # Performance optimization flags
        self.use_fast_mode = getattr(config, 'use_fast_mode', True)
        self.mtf_downsample_threshold = getattr(config, 'mtf_downsample_threshold', 100)
        
        # Track execution times for methods
        self.method_times = {}
        
        interpolation = {
            "bilinear": Image.BILINEAR,
            "nearest": Image.NEAREST,
            "bicubic": Image.BICUBIC,
        }[self.interpolation]
        self.input_resize = self.safe_resize(
            (self.image_size, self.image_size), 
            interpolation=interpolation
        )

    def normalize_minmax(self, x, eps=1e-8):
        """Min-max normalization with stable numerical handling
        
        Args:
            x: Input tensor to normalize
            eps: Small constant to avoid division by zero
            
        Returns:
            Normalized tensor with values in range [0,1]
        """
        if x.numel() == 0:
            return torch.zeros_like(x)
            
        x_min = x.min()
        x_max = x.max()
        
        # Check if range is too small (effectively constant)
        if x_max - x_min < eps:
            return torch.zeros_like(x)
            
        # Scale to [0,1] range
        return (x - x_min) / (x_max - x_min + eps)

    def segmentation(self, x):
        """Convert time series to segmented image representation
        
        Args:
            x: Input tensor [B, L, D]
            
        Returns:
            Tensor [B, 1, image_size, image_size]
        """
        B, L, D = x.shape
        x = einops.rearrange(x, 'b s d -> b d s')  # [B, D, L]
        
        # Calculate padding if needed for periodicity
        pad_left = 0
        if L % self.periodicity != 0:
            pad_left = self.periodicity - L % self.periodicity
        x_pad = F.pad(x, (pad_left, 0), mode='replicate')
        
        # Reshape into 2D grid efficiently using einops
        x_2d = einops.rearrange(
            x_pad,
            'b d (p f) -> b d f p',
            p=x_pad.size(-1) // self.periodicity,
            f=self.periodicity
        )
        
        # Interpolate to desired image size
        x_resize = F.interpolate(
            x_2d,
            size=(self.image_size, self.image_size),
            mode='bilinear',
            align_corners=False
        )
        
        # Process all channels in batch for better efficiency
        x_channels = torch.zeros(B, D, 1, self.image_size, self.image_size, device=x.device)
        
        # Vectorize channel processing where possible
        for i in range(D):
            channel = x_resize[:, i:i+1]  # [B, 1, H, W]
            channel = self.normalize_minmax(channel)
            x_channels[:, i] = channel
        
        # Average across channels
        x_combined = torch.mean(x_channels, dim=1)
        
        # Apply grid pattern using slicing for efficiency
        grid_size = self.image_size // 8
        grid_mask = torch.ones_like(x_combined)
        grid_mask[:, :, ::grid_size] = 0.95
        grid_mask[:, :, :, ::grid_size] = 0.95
        x_combined = x_combined * grid_mask
        
        return x_combined

    def gramian_angular_field(self, x):
        """Convert time series to Gramian Angular Field images
        Based on pyts implementation approach
        
        Args:
            x: Input tensor [B, L, D]
            
        Returns:
            Tensor [B, 1, image_size, image_size]
        """
        B, L, D = x.shape
        
        # Step 1: Normalize time series to [-1,1] for angular conversion
        x_norm = self.normalize_minmax(x) * 2 - 1 
        
        # Step 2: Convert to angular space (arccos)
        # Add small epsilon to avoid numerical issues at boundaries
        theta = torch.arccos(x_norm.clamp(-1 + 1e-6, 1 - 1e-6))
        
        # Pre-allocate output tensor
        gaf = torch.zeros(B, D, L, L, device=x.device)
        
        # Step 3: Calculate GAF for each batch/dimension efficiently
        for b in range(B):
            for d in range(D):
                # Vectorized outer operation using broadcasting
                # This is more efficient than nested loops
                angle_i = theta[b, :, d].unsqueeze(1)  # [L, 1]
                angle_j = theta[b, :, d].unsqueeze(0)  # [1, L]
                
                if self.gaf_method == 'summation':  # GASF
                    # cos(θi + θj) = GAF summation method
                    gaf_matrix = torch.cos(angle_i + angle_j)
                else:  # GADF
                    # sin(θi - θj) = GAF difference method
                    gaf_matrix = torch.sin(angle_i - angle_j)
                    
                gaf[b, d] = self.normalize_minmax(gaf_matrix)
        
        # Average across dimensions (channels)
        gaf = gaf.mean(dim=1, keepdim=True)  # [B, 1, L, L]
        
        # Resize to target dimensions
        gaf = F.interpolate(
            gaf, 
            size=(self.image_size, self.image_size),
            mode='bilinear', 
            align_corners=False
        )
        
        return gaf

    def recurrence_plot(self, x):
        """Convert time series to Recurrence Plot images
        Based on pyts implementation approach
        
        Args:
            x: Input tensor [B, L, D]
            
        Returns:
            Tensor [B, 1, image_size, image_size]
        """
        B, L, D = x.shape
        rp = torch.zeros(B, 1, L, L, device=x.device)
        
        # Implement threshold calculation based on rp_threshold parameter
        for b in range(B):
            # Compute pairwise distances more efficiently
            x_b = x[b]  # [L, D]
            x_i = x_b.unsqueeze(1)  # [L, 1, D]
            x_j = x_b.unsqueeze(0)  # [1, L, D]
            
            # Compute distance matrix in one vectorized operation
            distances = torch.norm(x_i - x_j, dim=2)
            
            if self.rp_threshold == 'point':
                # Use percentage threshold
                threshold = torch.quantile(distances, self.rp_percentage / 100.0)
                binary_matrix = (distances <= threshold).float()
                rp[b, 0] = binary_matrix
            elif self.rp_threshold == 'distance':
                # Use fixed distance threshold
                threshold = self.rp_percentage / 100.0
                binary_matrix = (distances <= threshold).float()
                rp[b, 0] = binary_matrix
            else:
                # Use Gaussian kernel (continuous RP)
                sigma = torch.std(distances)
                rp[b, 0] = torch.exp(-distances**2 / (2 * sigma**2))
        
        # Resize to target dimensions
        rp = F.interpolate(
            rp, 
            size=(self.image_size, self.image_size),
            mode='bilinear', 
            align_corners=False
        )
        
        return rp

    def stft_spectrogram(self, x):
        """Convert time series to STFT spectrogram images
        Based on improved implementation with faster computation
        
        Args:
            x: Input tensor [B, L, D]
            
        Returns:
            Tensor [B, 1, image_size, image_size]
        """
        B, L, D = x.shape
        
        # Parameters for STFT - use class parameters
        n_fft = min(self.stft_window_size, L)
        hop_length = max(1, self.stft_hop_length)  # More efficient with larger hop
        win_length = n_fft
        
        # Create window once for efficiency
        window = torch.hann_window(win_length, device=x.device)
        
        # Pre-allocate output tensor
        n_freq_bins = n_fft // 2 + 1
        n_time_bins = max(1, (L - win_length) // hop_length + 1)
        spectrograms = torch.zeros(B, D, n_freq_bins, n_time_bins, device=x.device)
        
        # Compute STFT for each sample and channel
        for b in range(B):
            # Process all channels for this batch at once if possible
            for d in range(D):
                # Normalize input
                ts = self.normalize_minmax(x[b, :, d])
                
                # Compute STFT
                stft_result = torch.stft(
                    ts, 
                    n_fft=n_fft,
                    hop_length=hop_length,
                    win_length=win_length,
                    window=window,
                    return_complex=True,
                    pad_mode='constant'
                )
                
                # Calculate magnitude spectrum (log scale for better visualization)
                magnitude = torch.log1p(torch.abs(stft_result))
                
                # Handle dimension mismatch by reshaping if needed
                if magnitude.shape != spectrograms[b, d].shape:
                    # Resize the magnitude to match expected dimensions
                    magnitude = F.interpolate(
                        magnitude.unsqueeze(0).unsqueeze(0),
                        size=spectrograms[b, d].shape,
                        mode='bilinear',
                        align_corners=False
                    ).squeeze(0).squeeze(0)
                
                spectrograms[b, d] = self.normalize_minmax(magnitude)
        
        # Average across dimensions
        spectrograms = spectrograms.mean(dim=1, keepdim=True)
        
        # Resize to target dimensions
        spectrograms = F.interpolate(
            spectrograms, 
            size=(self.image_size, self.image_size),
            mode='bilinear',
            align_corners=False
        )
        
        return spectrograms

    def wavelet_transform(self, x):
        """Convert time series to Wavelet transform images
        Improved implementation based on time2img library approach
        
        Args:
            x: Input tensor [B, L, D]
            
        Returns:
            Tensor [B, 1, image_size, image_size]
        """
        B, L, D = x.shape
        
        # 选择合适的小波类型
        wavelet_type = self.wavelet_type  # 默认'morl'
        
        # 计算适当的尺度范围，使用对数间隔以覆盖不同频率
        scales = torch.logspace(0, np.log10(L/2), 32, base=10, device=x.device)
        
        # 预分配输出张量
        scalograms = torch.zeros(B, D, int(len(scales)), L, device=x.device)
        
        for b in range(B):
            for d in range(D):
                # 归一化时间序列
                ts = self.normalize_minmax(x[b, :, d])
                
                # 将张量转换为NumPy以使用PyWavelets库
                ts_np = ts.cpu().numpy()
                
                # 使用连续小波变换(CWT)而不是离散小波变换(DWT)
                # 这更适合视觉表示
                try:
                    import pywt
                    
                    # 计算CWT
                    coeffs, _ = pywt.cwt(ts_np, scales.cpu().numpy(), wavelet_type)
                    
                    # 转换回张量
                    coeff_tensor = torch.tensor(coeffs, device=x.device)
                    
                    # 应用幅度变换并归一化以增强可视化效果
                    if self.use_log_scale:
                        coeff_tensor = torch.log1p(torch.abs(coeff_tensor))
                    else:
                        coeff_tensor = torch.abs(coeff_tensor)
                    
                    # 归一化到[0,1]范围
                    scalograms[b, d] = self.normalize_minmax(coeff_tensor)
                    
                except ImportError:
                    # 如果PyWavelets不可用，使用简化实现
                    print("PyWavelets库不可用，使用简化的小波变换实现")
                    
                    # 使用简单的正弦波作为小波(简化模拟)
                    for i, scale in enumerate(scales):
                        scale_val = scale.item()
                        wavelet = torch.zeros(L, device=x.device)
                        
                        # 创建具有不同比例的小波
                        t = torch.arange(L, device=x.device)
                        center = L / 2
                        
                        # 创建高斯调制的正弦波
                        sigma = scale_val
                        wavelet = torch.sin(2 * np.pi * t / scale_val) * torch.exp(-(t - center)**2 / (2 * sigma**2))
                        
                        # 归一化小波
                        wavelet = wavelet / torch.norm(wavelet)
                        
                        # 计算卷积(相关性)
                        for j in range(L):
                            # 确保索引在范围内
                            indices = torch.arange(L, device=x.device)
                            valid_idx = (indices >= 0) & (indices < L)
                            
                            # 卷积计算
                            if j + wavelet.shape[0] <= L:
                                scalograms[b, d, i, j] = torch.sum(ts[j:j+wavelet.shape[0]] * wavelet[valid_idx])
                            else:
                                # 边界处理
                                overlap = L - j
                                scalograms[b, d, i, j] = torch.sum(ts[j:] * wavelet[:overlap])
                
                # 应用颜色映射增强视觉效果
                # 选择"jet"或"rainbow"色彩映射(模拟matplotlib效果)
                # 这种方法创建类似热图的彩色表示
                scalogram = scalograms[b, d]
                
                # 确保亮度足够 - 这是解决黑屏问题的关键
                if scalogram.max() - scalogram.min() < 1e-6:
                    # 如果几乎是恒定的，添加一些噪声以提高可见度
                    scalogram = scalogram + 0.1 * torch.rand_like(scalogram)
                
                # 将范围拉伸到[0.2, 1.0]，避免太暗
                scalogram = 0.2 + 0.8 * self.normalize_minmax(scalogram)
                
                # 更新原始张量
                scalograms[b, d] = scalogram
        
        # 按通道平均
        scalograms = scalograms.mean(dim=1, keepdim=True)
        
        # 调整为目标尺寸
        scalograms = F.interpolate(
            scalograms,
            size=(self.image_size, self.image_size),
            mode='bilinear',
            align_corners=False
        )
        
        # 最终确保输出可见且标准化
        scalograms = torch.clamp(scalograms, 0.05, 1.0)  # 防止全黑
        
        return scalograms
    
    def mel_filterbank(self, x):
        """Convert time series to Mel filterbank spectrogram
        New method based on D2I-Group implementation
        
        Args:
            x: Input tensor [B, L, D]
            
        Returns:
            Tensor [B, 1, image_size, image_size]
        """
        B, L, D = x.shape
        
        # Parameters for STFT
        n_fft = min(self.stft_window_size, L)
        hop_length = max(1, self.stft_hop_length)
        win_length = n_fft
        
        # Create window
        window = torch.hann_window(win_length, device=x.device)
        
        # Number of frequency bins and time frames
        n_freq_bins = n_fft // 2 + 1
        n_time_bins = max(1, (L - win_length) // hop_length + 1)
        
        # Pre-allocate tensor for spectrograms
        spectrograms = torch.zeros(B, D, n_freq_bins, n_time_bins, device=x.device)
        
        # Compute STFT for each batch and channel
        for b in range(B):
            for d in range(D):
                # Normalize input
                ts = self.normalize_minmax(x[b, :, d])
                
                # Compute STFT
                stft_result = torch.stft(
                    ts, 
                    n_fft=n_fft,
                    hop_length=hop_length,
                    win_length=win_length,
                    window=window,
                    return_complex=True,
                    pad_mode='constant'
                )
                
                # Calculate power spectrogram
                power_spec = torch.abs(stft_result)**2
                
                # Handle dimension mismatch by reshaping if needed
                if power_spec.shape != spectrograms[b, d].shape:
                    # Resize the power spectrogram to match expected dimensions
                    power_spec = F.interpolate(
                        power_spec.unsqueeze(0).unsqueeze(0),
                        size=spectrograms[b, d].shape,
                        mode='bilinear',
                        align_corners=False
                    ).squeeze(0).squeeze(0)
                
                spectrograms[b, d] = power_spec
        
        # Create mel filterbank
        # Calculate frequency range
        sample_rate = 1.0  # Normalized sample rate
        freqs = torch.fft.rfftfreq(n_fft, d=1.0/sample_rate, device=x.device)
        
        if self.use_mel:
            # Create mel-spaced filters (approximation of librosa's mel filterbank)
            mel_min = 2595 * torch.log10(1 + freqs[0] / 700)
            mel_max = 2595 * torch.log10(1 + freqs[-1] / 700)
            mel_points = torch.linspace(mel_min, mel_max, self.num_filters + 2, device=x.device)
            freq_points = 700 * (10 ** (mel_points / 2595) - 1)
            
            # Create triangular filters
            filter_bank = torch.zeros(self.num_filters, n_freq_bins, device=x.device)
            
            for i in range(self.num_filters):
                f_left = freq_points[i]
                f_center = freq_points[i + 1]
                f_right = freq_points[i + 2]
                
                # Create triangular filter using vectorized operations
                left_mask = (freqs >= f_left) & (freqs <= f_center)
                right_mask = (freqs >= f_center) & (freqs <= f_right)
                
                # Calculate slopes
                left_slope = (freqs[left_mask] - f_left) / (f_center - f_left)
                right_slope = (f_right - freqs[right_mask]) / (f_right - f_center)
                
                # Assign to filter bank
                filter_bank[i, left_mask] = left_slope
                filter_bank[i, right_mask] = right_slope
        else:
            # Create linear-spaced filters
            bandwidth = freqs[-1] / self.num_filters
            filter_bank = torch.zeros(self.num_filters, n_freq_bins, device=x.device)
            
            for i in range(self.num_filters):
                center = (i + 0.5) * bandwidth
                filter_bank[i] = torch.exp(-0.5 * ((freqs - center) / (bandwidth / 2)) ** 2)
        
        # Apply filter bank to spectrograms
        mel_spectrograms = torch.zeros(B, D, self.num_filters, n_time_bins, device=x.device)
        
        for b in range(B):
            for d in range(D):
                # Matrix multiplication to apply filters
                try:
                    mel_spectrograms[b, d] = torch.matmul(filter_bank, spectrograms[b, d])
                except RuntimeError as e:
                    # Handle dimension mismatch
                    print(f"Dimension mismatch: {filter_bank.shape}, {spectrograms[b, d].shape}")
                    # Try reshaping filter_bank or spectrograms
                    if filter_bank.shape[1] != spectrograms[b, d].shape[0]:
                        # Adjust filter_bank to match spectrogram dimensions
                        resized_filter = F.interpolate(
                            filter_bank.unsqueeze(0),
                            size=(spectrograms[b, d].shape[0]),
                            mode='linear',
                            align_corners=False
                        ).squeeze(0)
                        mel_spectrograms[b, d] = torch.matmul(resized_filter, spectrograms[b, d])
        
        # Convert to log scale
        mel_spectrograms = 10 * torch.log10(mel_spectrograms + 1e-6)
        
        # Normalize
        mel_spectrograms = self.normalize_minmax(mel_spectrograms)
        
        # Average across dimensions
        mel_spectrograms = mel_spectrograms.mean(dim=1, keepdim=True)
        
        # Resize to target dimensions
        mel_spectrograms = F.interpolate(
            mel_spectrograms,
            size=(self.image_size, self.image_size),
            mode='bilinear',
            align_corners=False
        )
        
        return mel_spectrograms
    
    def markov_transition_field(self, x, n_bins=8):
        """Convert time series to Markov Transition Field (MTF)
        Optimized implementation with vectorized operations
        
        Args:
            x: Input tensor [B, L, D]
            n_bins: Number of bins for quantization
            
        Returns:
            Tensor [B, 1, image_size, image_size]
        """
        B, L, D = x.shape
        mtf = torch.zeros(B, D, L, L, device=x.device)
        
        # 下采样因子，对于大的L，可以考虑下采样以加速计算
        downsample_factor = 1
        if L > self.mtf_downsample_threshold and self.use_fast_mode:
            downsample_factor = L // self.mtf_downsample_threshold + 1
            effective_L = L // downsample_factor
            print(f"Downsampling time series from {L} to {effective_L} for MTF calculation")
        else:
            effective_L = L
        
        for b in range(B):
            for d in range(D):
                # 归一化时间序列
                ts = self.normalize_minmax(x[b, :, d])
                
                # 下采样（如果需要）
                if downsample_factor > 1:
                    ts = ts[::downsample_factor]
                    curr_L = len(ts)
                else:
                    curr_L = L
                
                # 量化为n_bins个箱子
                bins = torch.linspace(0, 1, n_bins + 1, device=x.device)
                digitized = torch.zeros(curr_L, dtype=torch.long, device=x.device)
                
                # 向量化量化操作
                for i in range(n_bins):
                    if i < n_bins - 1:
                        mask = (ts >= bins[i]) & (ts < bins[i + 1])
                    else:
                        mask = (ts >= bins[i])
                    digitized[mask] = i
                
                # 创建一阶马尔可夫链转移矩阵
                transitions = torch.zeros(n_bins, n_bins, device=x.device)
                
                # 向量化计算转移概率
                for i in range(curr_L - 1):
                    transitions[digitized[i], digitized[i+1]] += 1
                
                # 按行归一化
                row_sums = transitions.sum(dim=1, keepdim=True)
                row_sums[row_sums == 0] = 1  # 避免除零
                transitions = transitions / row_sums
                
                # 向量化创建MTF
                # 创建digitized值的外积以一次性索引所有组合
                i_indices = digitized.unsqueeze(1).expand(curr_L, curr_L)
                j_indices = digitized.unsqueeze(0).expand(curr_L, curr_L)
                
                # 使用提前计算的索引直接创建MTF
                mtf_small = transitions[i_indices, j_indices]
                
                # 如果下采样了，需要调整大小回原始大小
                if downsample_factor > 1:
                    mtf_resized = F.interpolate(
                        mtf_small.unsqueeze(0).unsqueeze(0),
                        size=(L, L),
                        mode='bilinear',
                        align_corners=False
                    ).squeeze(0).squeeze(0)
                    mtf[b, d] = mtf_resized
                else:
                    mtf[b, d] = mtf_small
        
        # 跨维度平均
        mtf = mtf.mean(dim=1, keepdim=True)
        
        # 调整为目标尺寸
        mtf = F.interpolate(
            mtf,
            size=(self.image_size, self.image_size),
            mode='bilinear',
            align_corners=False
        )
        
        return mtf

    def norm(self, x):
        """Final normalization ensuring output is in range [0,1]
        
        Args:
            x: Input tensor
            
        Returns:
            Normalized tensor with values in range [0,1]
        """
        # Shift to make minimum zero
        x = x - x.min()
        
        # Scale to [0,1], avoiding division by zero
        max_val = x.max()
        if max_val > 0:
            x = x / (max_val + 1e-6)
            
        return x

    @torch.no_grad()
    def save_images(self, images, method, batch_idx):
        """Save generated images for visualization
        
        Args:
            images: Tensor of images to save [B, 1, H, W]
            method: Method name for filename
            batch_idx: Batch index for filename
        """
        save_dir = "image_visualization"
        os.makedirs(save_dir, exist_ok=True)
        
        for i, img_tensor in enumerate(images):
            # 转换单通道图像为彩色图像
            if img_tensor.shape[0] == 1:  # 如果是单通道
                # 应用彩色映射 (类似jet或viridis)
                # 首先将张量转为CPU numpy数组
                gray_img = img_tensor[0].cpu().numpy()
                
                # 创建彩色映射
                import matplotlib.cm as cm
                colored_img = cm.viridis(gray_img)  # 应用viridis颜色映射
                colored_img = colored_img[:, :, :3]  # 去掉alpha通道
                
                # 确保值在[0,255]范围内
                colored_img = (colored_img * 255).astype(np.uint8)
                
                # 创建PIL图像
                from PIL import Image
                img = Image.fromarray(colored_img)
            elif img_tensor.shape[0] == 3:  # 已经是彩色
                # 直接转换RGB张量为图像
                rgb_img = img_tensor.permute(1, 2, 0).cpu().numpy()
                rgb_img = (rgb_img * 255).clip(0, 255).astype(np.uint8)
                img = Image.fromarray(rgb_img)
            else:
                # 处理其他通道数的情况
                other_img = img_tensor.mean(dim=0).cpu().numpy()  # 通道平均
                other_img = (other_img * 255).clip(0, 255).astype(np.uint8)
                img = Image.fromarray(other_img, mode='L')
                
            # 保存图像
            img.save(os.path.join(save_dir, f"image_{method}_{batch_idx}_{i}.png"))
            
        # 在控制台输出保存位置信息
        print(f"保存图像到 {save_dir} 目录")

    def forward(self, x, method='seg', save_images=False):
        """Convert time series to image representation
        
        Args:
            x: Input tensor [B, L, D] (e.g., [32, 96, 7])
            method: Transformation method - 'seg', 'gaf', 'rp', 'stft', 'wavelet', 
                   'mel', 'mtf'
            save_images: Whether to save visualization
            
        Returns:
            Tensor [B, 1, image_size, image_size]
        """
        B, L, D = x.shape
        
        # Time the execution of the selected method
        start_time = time.time()
        
        try:
            # Select appropriate transformation method
            if method == 'seg':
                output = self.segmentation(x)
            elif method == 'gaf':
                output = self.gramian_angular_field(x)
            elif method == 'rp':
                output = self.recurrence_plot(x)
            elif method == 'stft':
                output = self.stft_spectrogram(x)
            elif method == 'wavelet':
                output = self.wavelet_transform(x)
            elif method == 'mel':
                output = self.mel_filterbank(x)
            elif method == 'mtf':
                output = self.markov_transition_field(x)
            else:
                raise ValueError(f"Unknown method: {method}. Choose from 'seg', 'gaf', 'rp', 'stft', 'wavelet', 'mel', 'mtf'")
            
            # Ensure output has correct dimensions
            if output.dim() != 4 or output.size(1) != 1 or output.size(2) != self.image_size or output.size(3) != self.image_size:
                print(f"Warning: Output shape from method '{method}' is {output.shape}, resizing to [B, 1, {self.image_size}, {self.image_size}]")
                # Ensure output has 4 dimensions [B, C, H, W]
                if output.dim() == 2:
                    output = output.unsqueeze(1).unsqueeze(1)  # [B, 1, 1, D]
                elif output.dim() == 3:
                    if output.size(1) == output.size(2):  # Probably [B, H, W]
                        output = output.unsqueeze(1)  # [B, 1, H, W]
                    else:  # Probably [B, C, D]
                        output = output.unsqueeze(2)  # [B, C, 1, D]
                
                # Resize to target dimensions
                output = F.interpolate(
                    output, 
                    size=(self.image_size, self.image_size),
                    mode='bilinear',
                    align_corners=False
                )
                
                # Ensure channel dimension is 1
                if output.size(1) != 1:
                    output = output.mean(dim=1, keepdim=True)
            
            # Measure and record execution time
            end_time = time.time()
            exec_time = end_time - start_time
            
            # Update running statistics
            if method not in self.method_times:
                self.method_times[method] = []
            self.method_times[method].append(exec_time)
            avg_time = sum(self.method_times[method]) / len(self.method_times[method])
            
            print(f"Method {method} execution time: {exec_time:.4f} seconds (avg: {avg_time:.4f}s)")
            
            # Final normalization to ensure [0,1] range
            output = self.norm(output)

            # Save debug images if requested
            if save_images:
                self.save_images(output, method, B)
            
            return output
            
        except Exception as e:
            print(f"Error in {method} transformation: {str(e)}")
            print("Falling back to segmentation method")
            # Fall back to segmentation method which is most reliable
            output = self.segmentation(x)
            output = self.norm(output)
            return output

    @staticmethod
    def safe_resize(size, interpolation):
        """Safely create a resize operation with or without antialias option
        
        Args:
            size: Target size
            interpolation: Interpolation method
            
        Returns:
            Resize transform
        """
        signature = inspect.signature(Resize)
        params = signature.parameters
        if 'antialias' in params:
            return Resize(size, interpolation, antialias=False)
        else:
            return Resize(size, interpolation)

class FFTTransformer(nn.Module):
    def __init__(self, config=None):
        super(FFTTransformer, self).__init__()
        self.config = config
        self.register_buffer('window', None)

    def forward(self, x):
        if x.dim() == 3:
            x = x.reshape(x.shape[0], -1)
        if self.window is None or self.window.size(-1) != x.size(-1):
            self.window = torch.hann_window(x.size(-1), device=x.device)
        x = x * self.window
        x_fft = rfft(x, dim=1)
        return torch.cat([x_fft.real, x_fft.imag], dim=-1)

class LatentDiffusionModel(nn.Module):
    def __init__(self, config):
        super(LatentDiffusionModel, self).__init__()
        self.config = config
        self.d_ff = config.d_ff  # 768
        self.d_ldm = config.d_ldm  # 256
        self.unet_layers = config.unet_layers
        self.image_size = config.image_size
        self.use_ddim = getattr(config, 'use_ddim', False)
        self.autoencoder = AutoencoderKL.from_pretrained(
            "CompVis/stable-diffusion-v1-4", subfolder="vae"
        ) 
        self.text_encoder = BertModel.from_pretrained("bert-base-uncased")
        self.tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

        if config.freeze_ldm:
            for param in self.autoencoder.parameters():
                param.requires_grad = False  # Freeze Autoencoder parameters
            
            for param in self.text_encoder.parameters():
                param.requires_grad = False  # Freeze Text Encoder parameters
        
        self.unet = UNet2DConditionModel(
            sample_size=self.image_size,
            in_channels=4,
            out_channels=4,
            layers_per_block=self.unet_layers, 
            #block_out_channels=(32,64,128), # we do previous experiments using this
            block_out_channels=(8,24,32), 
            down_block_types=("DownBlock2D", "AttnDownBlock2D", "AttnDownBlock2D"),
            up_block_types=("AttnUpBlock2D", "AttnUpBlock2D", "UpBlock2D"),
            attention_head_dim=4,
            use_linear_projection=True,
            cross_attention_dim=256,
            norm_num_groups=8
        )
        
        self.freq_embedding_projection = nn.Sequential(
            nn.Linear(config.freq_embedding_dim, self.d_ldm),
            nn.LayerNorm(self.d_ldm),
            # nn.ReLU()
            nn.GELU()
        )
        
        self.text_projection = nn.Sequential(
            nn.Linear(self.d_ff, self.d_ldm),
            nn.LayerNorm(self.d_ldm),
            # nn.ReLU()
            nn.GELU()
        )
        
        self.fusion_layer = nn.Sequential(
            nn.Linear(self.d_ldm * 2, self.d_ldm),
            nn.LayerNorm(self.d_ldm),
            # nn.ReLU()
            nn.GELU()
        )
        
        if self.use_ddim:
            self.scheduler = DDIMScheduler(
                beta_start=config.beta_start,
                beta_end=config.beta_end,
                beta_schedule="scaled_linear",
                clip_sample=True,
                set_alpha_to_one=False
            )
        else:
            self.scheduler = DDPMScheduler(
                beta_start=config.beta_start,
                beta_end=config.beta_end,
                beta_schedule="scaled_linear",
                num_train_timesteps=config.num_timesteps,
                clip_sample=True,
                prediction_type="epsilon"
            )
        self.inference_steps = getattr(config, 'inference_steps', 50)

    def _initialize_buffers(self, device):
        """Initialize or update cached tensors"""
        if not hasattr(self, 'alphas') or self.alphas.device != device:
            self.scheduler.alphas_cumprod = self.scheduler.alphas_cumprod.to(device)
            timesteps = torch.arange(self.scheduler.num_train_timesteps, device=device)
            self.register_buffer('alphas', self.scheduler.alphas_cumprod[timesteps])
            self.register_buffer('alphas_prev', 
                torch.cat([self.scheduler.alphas_cumprod[:1], 
                          self.scheduler.alphas_cumprod[:-1]]))
            self.register_buffer('sqrt_one_minus_alphas', 
                torch.sqrt(1 - self.alphas))

    def forward(self, image_input, TC=None, FC=None):
        B = image_input.size(0)
        device = image_input.device
        
        if isinstance(self.scheduler, DDPMScheduler):
            if self.scheduler.alphas_cumprod.device != device:
                self.scheduler.alphas_cumprod = self.scheduler.alphas_cumprod.to(device)
            self._initialize_buffers(device)
        
        with torch.no_grad():
            latent_dist = self.autoencoder.encode(image_input).latent_dist
            latent = latent_dist.sample()
            latent = latent * 0.18215

        if TC is not None:
            tokenized = self.tokenizer(TC, return_tensors="pt", padding=True, truncation=True).to(device)
            text_inputs = self.text_encoder(**tokenized).last_hidden_state
            text_embeddings = torch.mean(text_inputs, dim=1)
            text_embeddings = self.text_projection(text_embeddings)
        else:
            text_embeddings = torch.zeros(B, self.d_ldm, device=device)

        if FC is not None:
            freq_embeddings = self.freq_embedding_projection(FC)
        else:
            freq_embeddings = torch.zeros(B, self.d_ldm, device=device)
    
        if text_embeddings.size(0) == 1 and freq_embeddings.size(0) > 1:
            text_embeddings = text_embeddings.repeat(freq_embeddings.size(0), 1)
        
        combined_embeddings = torch.cat([text_embeddings, freq_embeddings], dim=1)
        combined_embeddings = self.fusion_layer(combined_embeddings)
        conditioning = combined_embeddings.unsqueeze(1)
        
        latents = latent.clone()

        if self.use_ddim:
            self.scheduler.set_timesteps(self.inference_steps, device=device)
            timesteps = torch.randint(0, self.inference_steps, size=(B,), device=device).long()
        else:
            timesteps = torch.randint(
                low=0, 
                high=self.scheduler.num_train_timesteps, 
                size=(B,),
                device=device
            ).long()

        noise = torch.randn_like(latents)
        noisy_latents = self.scheduler.add_noise(latents, noise, timesteps)
        
        noise_pred = self.unet(noisy_latents, timesteps, encoder_hidden_states=conditioning).sample
        
        result_latents = []
        for i in range(B):
            step_output = self.scheduler.step(
                model_output=noise_pred[i:i+1],
                sample=noisy_latents[i:i+1],
                timestep=timesteps[i].unsqueeze(0)
            )
            result_latents.append(step_output.prev_sample)
        
        latents = torch.cat(result_latents, dim=0)
        
        with torch.no_grad():
            reconstructed_image = self.autoencoder.decode(latents / 0.18215).sample
        
        return reconstructed_image

class Model(nn.Module):
    def __init__(self, config, **kwargs):
        super(Model, self).__init__()
        self.task_name = config.task_name
        self.pred_len = config.pred_len
        self.seq_len = config.seq_len
        self.out_dim = config.c_out
        self.align_const = config.align_const
        
        self.enable_memory_tracking = False  # Enable memory tracking
        self.output_type = "full" # for ablation

        config.description = config.content
        print("Dataset description:", config.description)
        config.freq_embedding_dim = config.enc_in * config.seq_len + 2
        self.config = config
        
        self.mapping = nn.Linear(config.enc_in, self.out_dim)
        self.vision_encoder = TimeSeriesPixelEncoder(config)

        self.output_head = OutputHead(config)

        self.temporal_encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, config.factor, attention_dropout=config.dropout,
                                      output_attention=config.output_attention), 
                        config.d_model, config.n_heads
                    ),
                    config.d_model,
                    config.d_ff,
                    dropout=config.dropout,
                    activation=config.activation
                ) for _ in range(config.e_layers)
            ],
            norm_layer=nn.Sequential(
                Transpose(1,2), 
                nn.BatchNorm1d(config.d_model), 
                Transpose(1,2)
            )
        )

        self.head_nf = config.d_model * \
                       int((config.seq_len - config.patch_len) / config.stride + 2)
        self.temporal_head = FlattenHead(
            self.out_dim, self.head_nf, config.pred_len, head_dropout=config.dropout
        )

        # Description text of the data
        self.text_transformer = BertModel.from_pretrained('bert-base-uncased')

        # FFT Transformer for frequency domain
        self.fft_transformer = FFTTransformer(config)

        # Initialize diffusion model encoder
        self.diffusion_encoder = LatentDiffusionModel(config)

        # Patching and embedding
        self.patch_embedding = PatchEmbedding(
            config.d_model, config.patch_len, config.stride, config.padding, config.dropout
        )

        self.gate_dim = config.d_fusion
        self.gate = nn.Sequential(
            nn.Linear(config.c_out * 2, self.gate_dim),
            nn.LayerNorm(self.gate_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(self.gate_dim, self.gate_dim),
            nn.LayerNorm(self.gate_dim), 
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(self.gate_dim, 2),
            nn.Sigmoid()
        )

        self._init_weights()
        self._freeze_components()

        # self.timing_stats = {}
        # self.memory_stats = {}
        # print_trainable_parameters(self.diffusion_encoder, nn="diffusion_encoder")
        # print_trainable_parameters(self.vision_encoder, nn="vision_encoder")
        # print_trainable_parameters(self.output_head, nn="output_head")
        # print_trainable_parameters(self.temporal_encoder, nn="temporal_encoder")
        # print_trainable_parameters(self.temporal_head, nn="temporal_head")
        # print_trainable_parameters(self.text_transformer, nn="text_transformer")
        # print_trainable_parameters(self.fft_transformer, nn="fft_transformer")
        # print_trainable_parameters(self.fusion_layer, nn="fusion_layer")
        # print_trainable_parameters(self.gate, nn="gate")

    @contextmanager
    def timer(self, name):
        """Timer context manager"""
        if not self.enable_memory_tracking:
            yield
            return
            
        start = time.time()
        start_mem = cuda.memory_allocated()
        try:
            yield
        finally:
            end = time.time()
            end_mem = cuda.memory_allocated()
            
            if name not in self.timing_stats:
                self.timing_stats[name] = []
                self.memory_stats[name] = []
                
            self.timing_stats[name].append(end - start)
            self.memory_stats[name].append((end_mem - start_mem) / 1024**2)  # MB
            
            print(f"{name}: Time={end-start:.3f}s, Memory={self.memory_stats[name][-1]:.1f}MB")

    @staticmethod
    def safe_resize(size, interpolation):
        signature = inspect.signature(Resize)
        params = signature.parameters
        if 'antialias' in params:
            return Resize(size, interpolation, antialias=False)
        else:
            return Resize(size, interpolation)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                try:
                    nn.init.xavier_normal_(m.weight)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
                except:
                    print(m, "xavier_normal_ failed")
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        return self.forward(x_enc, x_mark_enc, x_dec, x_mark_dec)

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None, transformation_methods=None):
        B, L, D = x_enc.shape  # [B, L, D] => [32, 96, 7]

        # Normalize time series data
        with self.timer("Normalization"):
            x_enc, means, stdev = Normalization(x_enc)
            
        # Patching and embedding
        x_enc_t = x_enc.permute(0, 2, 1)  # [B, D, L] => [32, 7, 96]
        patches, n_vars = self.patch_embedding(x_enc_t)  # [BxD=224, n_vars=12, d_model=256]

        # Convert time series data to image data
        # [B, 1, img_size, img_size]
        with self.timer("Vision Encoding"):
            # 记录每个方法的执行时间
            encoding_times = {}
            
            # 如果指定了转换方法，则使用自定义方法组合
            if transformation_methods is not None:
                # 自动开启save_image
                save_images = True
                
                # Process each method if multiple methods are provided
                if isinstance(transformation_methods, list) and len(transformation_methods) > 1:
                    all_channels = []
                    for method in transformation_methods:
                        start = time.time()
                        channel = self.vision_encoder(x_enc_t, method=method, save_images=save_images)
                        encoding_times[method] = time.time() - start
                        all_channels.append(channel)
                    
                    # 确保输出是[B,3,W,H]的彩色图像
                    if len(all_channels) >= 3:
                        # 使用前三个方法作为RGB通道
                        image_output = torch.cat(all_channels[:3], dim=1)
                    else:
                        # 如果方法少于3个，复制现有通道以获得3通道
                        while len(all_channels) < 3:
                            all_channels.append(all_channels[0])
                        image_output = torch.cat(all_channels[:3], dim=1)
                else:
                    # 单个方法提供 - 复制到3个通道以创建RGB图像
                    method = transformation_methods[0] if isinstance(transformation_methods, list) else transformation_methods
                    start = time.time()
                    image_channel = self.vision_encoder(x_enc_t, method=method, save_images=save_images)
                    encoding_times[method] = time.time() - start
                    
                    # 将单通道复制3次创建RGB图像
                    image_output = torch.cat([image_channel, image_channel, image_channel], dim=1)
                
                methods_str = transformation_methods if isinstance(transformation_methods, str) else "+".join(transformation_methods[:3])
                print(f"Using custom transformation methods: {methods_str}")
                print(f"Image output shape: {image_output.shape}")
            else:
                # 使用默认转换方法
                start = time.time()
                images_seg = self.vision_encoder(x_enc_t, method='seg', save_images=self.config.save_images)
                encoding_times['seg'] = time.time() - start
                
                start = time.time()
                images_gaf = self.vision_encoder(x_enc_t, method='gaf', save_images=self.config.save_images)
                encoding_times['gaf'] = time.time() - start
                
                start = time.time()
                images_rp = self.vision_encoder(x_enc_t, method='rp', save_images=self.config.save_images)
                encoding_times['rp'] = time.time() - start
                
                # 创建3通道RGB图像输出
                image_output = torch.cat([images_seg, images_gaf, images_rp], dim=1)  # [32, 3, 64, 64]
            
            # 打印各方法执行时间比较
            print("Time Series Encoding Method Timing:")
            for method, t in sorted(encoding_times.items(), key=lambda x: x[1]):
                print(f"  {method}: {t:.4f} seconds")

        if self.output_type == "without_seg" and transformation_methods is None:
            # 仅在使用默认转换方法时应用
            images_seg = torch.zeros_like(images_seg)
            image_output = torch.cat([images_seg, images_gaf, images_rp], dim=1)
            
        if self.output_type == "without_gaf" and transformation_methods is None:
            # 仅在使用默认转换方法时应用
            images_gaf = torch.zeros_like(images_gaf)
            image_output = torch.cat([images_seg, images_gaf, images_rp], dim=1)
            
        if self.output_type == "without_rp" and transformation_methods is None:
            # 仅在使用默认转换方法时应用
            images_rp = torch.zeros_like(images_rp)
            image_output = torch.cat([images_seg, images_gaf, images_rp], dim=1)

        # Generate the condition of the diffusion model
        freq_embedding = self.fft_transformer(x_enc.view(B, -1))  # [B, 2*DL+2] => [32, 674]
        prompt = generate_description(x_enc, self.config.description, self.pred_len, self.seq_len)

        # Reconstruct the image using latent diffusion model => [B, 3, img_size, img_size]
        self.use_ddim = True
        self.inference_steps = 10
        
        if self.output_type == 'without_ldm':  # Whether to use LDM reconstructed image modality
            image_reconstructed = image_output
        else:
            with torch.no_grad():
                if self.output_type == 'without_FC':
                    image_reconstructed = self.diffusion_encoder(image_output, TC=prompt, FC=None)
                elif self.output_type == 'without_TC':
                    image_reconstructed = self.diffusion_encoder(image_output, TC=None, FC=freq_embedding)
                else:
                    image_reconstructed = self.diffusion_encoder(image_output, TC=prompt, FC=freq_embedding)
        
        # Forecast time series data using the reconstructed image => [B, D, pred_len]
        visual_output_flat = self.output_head(image_reconstructed)  # [B, pred_len * out_dim]
        visual_output = visual_output_flat.view(B, self.pred_len, self.out_dim)  # [B, pred_len, out_dim]

        # 临时特征处理 - 使用时间编码器
        temporal_features, attns = self.temporal_encoder(patches)  # [BxD=224, channels=12, d_dim=256]
        temporal_features = temporal_features.view(B, D, temporal_features.size(-2), temporal_features.size(-1))  # [32, 7, 12, 256]
        
        # 动态调整temporal_head以适应当前输入
        try:
            # 标准方法：使用预定义的head_nf
            temporal_features = temporal_features.permute(0, 1, 3, 2)  # [32, 7, 256, 12]
            temporal_output = self.temporal_head(temporal_features).permute(0, 2, 1)  # [32, 7, 96] => [B=32, pred_len=96, out_dim=7]
        except RuntimeError as e:
            if "mat1 and mat2 shapes cannot be multiplied" in str(e):
                print(f"检测到维度不匹配，尝试动态调整temporal_head... (错误: {str(e)})")
                
                # 动态重新计算输入维度并调整
                B, D, d_model, n_vars = temporal_features.shape
                actual_nf = d_model * n_vars  # 计算实际的特征数
                
                print(f"预期的head_nf: {self.head_nf}, 实际特征数: {actual_nf}")
                
                # 如果是在测试环境中，创建一个临时的head
                temp_head = FlattenHead(self.out_dim, actual_nf, self.pred_len, 
                                        head_dropout=self.config.dropout).to(temporal_features.device)
                
                # 使用临时头进行前向传播
                temporal_output = temp_head(temporal_features).permute(0, 2, 1)
                print(f"使用动态调整的temporal_head (nf={actual_nf})进行前向传播")
            else:
                # 如果是其他错误，重新抛出
                raise e
            
        if self.output_type == 'without_TE':
            output = visual_output
        elif self.output_type == 'without_VE':
            output = temporal_output
        elif self.output_type == 'whathappen':
            output = visual_output + temporal_output
        else:
            # we only use this, outside of the ablation
            gate_input = torch.cat([temporal_output, visual_output], dim=-1)
            gate_weights = self.gate(gate_input)
            output = gate_weights[:, :, 0:1] * temporal_output + gate_weights[:, :, 1:2] * visual_output
    
        # Denormalize the output        
        output = output * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        output = output + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))

        return output  # [batch, pred_len, c_out]

    def _freeze_components(self):
        """Freeze pretrained model components that are not required to be trained"""
        # 1. Freeze most components in the Diffusion model
        if hasattr(self.diffusion_encoder, 'autoencoder'):
            for param in self.diffusion_encoder.autoencoder.parameters():
                param.requires_grad = False
        if hasattr(self.diffusion_encoder, 'text_encoder'):
            for param in self.diffusion_encoder.text_encoder.parameters():
                param.requires_grad = False
        # Only train UNet attention layers
        for name, param in self.diffusion_encoder.unet.named_parameters():
            if "attn" not in name:
                param.requires_grad = False
            
        # 2. Freeze other pretrained models
        for param in self.text_transformer.parameters():
            param.requires_grad = False
        
        # 3. Freeze specific layers in the vision encoder
        for name, param in self.vision_encoder.named_parameters():
            if "input_resize" in name or "normalize" in name:
                param.requires_grad = False

    def benchmark_encoders(self, x_enc, runs=3):
        """
        Benchmark the execution time of different encoding methods
        
        Args:
            x_enc: Input tensor [B, L, D]
            runs: Number of runs for each method to average timing
            
        Returns:
            Dictionary with method names as keys and average execution times as values
        """
        print("==== Benchmarking Time Series Encoding Methods ====")
        methods = ['seg', 'gaf', 'rp', 'stft', 'wavelet']
        results = {}
        
        # Ensure proper format for vision encoder
        x_enc_t = x_enc.permute(0, 2, 1)  # [B, D, L]
        
        for method in methods:
            total_time = 0
            
            for i in range(runs):
                # Clear CUDA cache if available to ensure fair comparison
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                
                start_time = time.time()
                _ = self.vision_encoder(x_enc_t, method=method, save_images=False)
                
                if torch.cuda.is_available():
                    torch.cuda.synchronize()  # Wait for all GPU operations to finish
                
                end_time = time.time()
                exec_time = end_time - start_time
                total_time += exec_time
                
                print(f"  Run {i+1}/{runs}: Method '{method}' took {exec_time:.4f} seconds")
            
            avg_time = total_time / runs
            results[method] = avg_time
            print(f"  Average time for '{method}': {avg_time:.4f} seconds")
            
        # Display methods from fastest to slowest
        print("\n==== Encoding Methods Ranked by Speed ====")
        for method, avg_time in sorted(results.items(), key=lambda x: x[1]):
            print(f"  {method}: {avg_time:.4f} seconds")
            
        return results

class FlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):  # x: [bs x nvars x d_model x patch_num]
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        return x

class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEmbedding, self).__init__()
        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model).float()
        pe.requires_grad = False

        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float()
                    * -(math.log(10000.0) / d_model)).exp()

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return self.pe[:, :x.size(1)]

class PatchEmbedding(nn.Module):
    def __init__(self, d_model, patch_len, stride, padding, dropout):
        super(PatchEmbedding, self).__init__()
        # Patching
        self.patch_len = patch_len
        self.stride = stride
        self.padding_patch_layer = nn.ReplicationPad1d((0, padding))

        # Backbone, Input encoding: projection of feature vectors onto a d-dim vector space
        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)

        # Positional embedding
        self.position_embedding = PositionalEmbedding(d_model)

        # Residual dropout
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Patching
        n_vars = x.shape[1]
        x = self.padding_patch_layer(x)
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        x = torch.reshape(x, (x.shape[0] * x.shape[1], x.shape[2], x.shape[3]))
        # Input encoding
        x = self.value_embedding(x) + self.position_embedding(x)
        return self.dropout(x), n_vars

class OutputHead(nn.Module):
    def __init__(self, config):
        super(OutputHead, self).__init__()
        self.pred_len = config.pred_len
        self.out_dim = config.c_out
        self.conv1 = nn.Conv2d(3, config.pred_len, kernel_size=3, padding=1)
        self.conv2 = nn.Linear(config.image_size * config.image_size, self.out_dim)
        self.bn = nn.BatchNorm2d(self.pred_len)
        # self.relu = nn.LeakyReLU(0.1)
        self.relu = nn.GELU()

    def forward(self, x):
        batch_size, channels, height, width = x.size()
        x = self.conv1(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.conv2(x.view(batch_size, self.pred_len, -1))
        x = self.relu(x)
        return x
    
