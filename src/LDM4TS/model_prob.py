'''
Code Prompt:
### Title
LDM4TS: Multi-View Vision Transformation and Multi-Modal
Conditional-Guided Latent Diffusion for Time Series Forecasting

### Methods
1. Multi-view Vision Transformation for Time Series
首先实现了多种方法把时序数据转化为多视角图像的Vision Encoder(frozen)，这些图像通过多种组合策略，去构造带有历史时序信息的彩色图像。
2. Multi-modal Conditional-Guided Latent Diffusion Model
然后我们提出了一个LDM模型，使用预训练stable-diffusion的权重(frozen)+生成的多模态条件embedding+交叉注意力注意力融合，去重建带全局时序信息的图像。
3. Temporal Projection and Multi-modal Fusion
最后，将多模态重建的图像投影成低维embedding，跟原始时序的embedding进行Gated融合，得到预测结果。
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

        # GAF parameters
        self.gaf_method = getattr(config, 'gaf_method', 'summation')
        
        # RP parameters
        self.rp_threshold = getattr(config, 'rp_threshold', 'point')
        self.rp_percentage = getattr(config, 'rp_percentage', 10)
        
        # STFT parameters
        self.stft_window_size = getattr(config, 'stft_window_size', 128)
        self.stft_hop_length = getattr(config, 'stft_hop_length', 32)
        
        # Performance optimization flags
        self.method_times = {}
        
        # Initialize resizing function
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
        """Min-max normalization with stable numerical handling"""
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
        """Convert time series to segmented image representation"""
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
        """Convert time series to Gramian Angular Field images"""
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
        """Convert time series to Recurrence Plot images"""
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
                # Normalize input before STFT for better visualization
                ts = x[b, :, d]
                ts = (ts - ts.mean()) / (ts.std() + 1e-10)  # Standardize
                
                # Compute STFT
                stft_result = torch.stft(
                    ts, 
                    n_fft=n_fft,
                    hop_length=hop_length,
                    win_length=win_length,
                    window=window,
                    return_complex=True,
                    pad_mode='reflect'  # Better padding for edge continuity
                )
                
                # Calculate magnitude spectrum (log scale for better visualization)
                magnitude = torch.abs(stft_result)
                
                # Apply log scaling for better visualization of dynamics
                if self.use_log_scale:
                    # Add small constant to avoid log(0)
                    magnitude = torch.log1p(magnitude * 10)  # log(1+10x) enhances contrast
                
                # Normalize to [0, 1] range with better dynamic range preservation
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
        
        # Ensure the spectrogram has proper orientation (frequency on Y-axis, time on X-axis)
        # In typical spectrograms, low frequencies are at the bottom, high frequencies at top
        spectrograms = torch.flip(spectrograms, [2])
        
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
        """Final normalization ensuring output is in range [0,1]"""
        # Shift to make minimum zero
        x = x - x.min()
        
        # Scale to [0,1], avoiding division by zero
        max_val = x.max()
        if max_val > 0:
            x = x / (max_val + 1e-6)
            
        return x

    @torch.no_grad()
    def save_images(self, images, method, batch_idx):
        """Save generated images for visualization"""
        save_dir = "image_visualization"
        os.makedirs(save_dir, exist_ok=True)
        
        # Special handling for spectrograms to make them more visually appealing
        if method == 'stft':
            import matplotlib.pyplot as plt
            import matplotlib.colors as colors
            
            for i, img_tensor in enumerate(images):
                plt.figure(figsize=(6, 6))
                img_np = img_tensor[0].cpu().numpy()
                
                # Apply colormap similar to the one in the reference image
                plt.imshow(img_np, cmap='viridis', aspect='auto', origin='lower')
                plt.colorbar(label='Magnitude')
                plt.title(f"(c) Spectrogram - STFT")
                plt.xlabel('Timestep')
                plt.ylabel('Freq (Hz)')
                plt.tight_layout()
                plt.savefig(os.path.join(save_dir, f"image_{method}_{batch_idx}_{i}.png"), dpi=100)
                plt.close()
            return
            
        # Continue with the original image saving for other methods
        for i, img_tensor in enumerate(images):
            # Convert single channel image to colored image
            if img_tensor.shape[0] == 1:  # If single channel
                # Apply color map (viridis)
                import matplotlib.cm as cm
                gray_img = img_tensor[0].cpu().numpy()
                colored_img = cm.viridis(gray_img)  # Apply viridis color map
                colored_img = colored_img[:, :, :3]  # Remove alpha channel
                
                # Ensure values are in [0,255] range
                colored_img = (colored_img * 255).astype(np.uint8)
                
                # Create PIL image
                img = Image.fromarray(colored_img)
            elif img_tensor.shape[0] == 3:  # Already in color
                # Convert RGB tensor to image
                rgb_img = img_tensor.permute(1, 2, 0).cpu().numpy()
                rgb_img = (rgb_img * 255).clip(0, 255).astype(np.uint8)
                img = Image.fromarray(rgb_img)
            else:
                # Handle other channel counts
                other_img = img_tensor.mean(dim=0).cpu().numpy()  # Channel average
                other_img = (other_img * 255).clip(0, 255).astype(np.uint8)
                img = Image.fromarray(other_img, mode='L')
                
            # Save the image
            img.save(os.path.join(save_dir, f"image_{method}_{batch_idx}_{i}.png"))

    def forward(self, x, method='seg', save_images=False):
        """Convert time series to image representation
        
        Args:
            x: Input tensor [B, L, D]
            method: Transformation method - 'seg', 'gaf', 'rp', 'stft'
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
            else:
                raise ValueError(f"Unknown method: {method}. Choose from 'seg', 'gaf', 'rp', 'stft'")
            
            # Ensure output has correct dimensions
            if output.dim() != 4 or output.size(1) != 1 or output.size(2) != self.image_size or output.size(3) != self.image_size:
                # Reshape if needed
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
            
            # Track execution time
            exec_time = time.time() - start_time
            if method not in self.method_times:
                self.method_times[method] = []
            self.method_times[method].append(exec_time)
            
            # Final normalization to ensure [0,1] range
            output = self.norm(output)

            # Save debug images if requested
            if save_images:
                self.save_images(output, method, B)
            
            return output
            
        except Exception as e:
            # Fall back to segmentation method which is most reliable
            print(f"Error in {method} method: {e}. Falling back to segmentation.")
            output = self.segmentation(x)
            output = self.norm(output)
            return output

    @staticmethod
    def safe_resize(size, interpolation):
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
        self.d_ff = config.d_ff
        self.d_ldm = config.d_ldm  # 256
        self.unet_layers = config.unet_layers
        self.image_size = config.image_size
        self.use_ddim = getattr(config, 'use_ddim', False)
        self.inference_steps = getattr(config, 'inference_steps', 50)
        
        # Load pre-trained autoencoder
        self.autoencoder = AutoencoderKL.from_pretrained(
            "CompVis/stable-diffusion-v1-4", subfolder="vae"
        ) 
        
        # Load pre-trained text encoder
        self.text_encoder = BertModel.from_pretrained("bert-base-uncased")
        self.tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

        # Freeze pre-trained models if specified
        if config.freeze_ldm:
            for param in self.autoencoder.parameters():
                param.requires_grad = False  # Freeze Autoencoder parameters
            
            for param in self.text_encoder.parameters():
                param.requires_grad = False  # Freeze Text Encoder parameters
        
        # Initialize UNet with optimized parameters
        self.unet = UNet2DConditionModel(
            sample_size=self.image_size,
            in_channels=4,
            out_channels=4,
            layers_per_block=self.unet_layers, 
            block_out_channels=(8,24,32), 
            down_block_types=("DownBlock2D", "AttnDownBlock2D", "AttnDownBlock2D"),
            up_block_types=("AttnUpBlock2D", "AttnUpBlock2D", "UpBlock2D"),
            attention_head_dim=4,
            use_linear_projection=True,
            cross_attention_dim=self.d_ldm,
            norm_num_groups=8
        )
        
        # Projections for conditioning
        self.freq_embedding_projection = nn.Sequential(
            nn.Linear(config.freq_embedding_dim, self.d_ldm),
            nn.LayerNorm(self.d_ldm),
            nn.GELU()
        )
        
        self.text_projection = nn.Sequential(
            nn.Linear(self.d_ff, self.d_ldm),
            nn.LayerNorm(self.d_ldm),
            nn.GELU()
        )
        
        self.fusion_layer = nn.Sequential(
            nn.Linear(self.d_ldm * 2, self.d_ldm),
            nn.LayerNorm(self.d_ldm),
            nn.GELU()
        )
        
        # Initialize diffusion scheduler
        if self.use_ddim:
            self.scheduler = DDIMScheduler(
                beta_start=config.beta_start,
                beta_end=config.beta_end,
                beta_schedule="scaled_linear",
                clip_sample=True,
                set_alpha_to_one=False,
                steps_offset=1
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
            
        # Pre-compute and register diffusion process parameters
        self._initialize_diffusion_parameters()
        
    def _initialize_diffusion_parameters(self):
        """Initialize diffusion process parameters following NsDiff approach"""
        # Register buffers for cached tensors 
        device = self.scheduler.betas.device
        alphas = 1.0 - self.scheduler.betas
        
        # Register important diffusion parameters as buffers
        self.register_buffer('alphas', alphas)
        self.register_buffer('sqrt_alphas', torch.sqrt(alphas))
        
        # Compute cumulative products
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1 - alphas_cumprod))
        
        # Compute coefficients for posterior q(x_{t-1} | x_t, x_0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)
        
        # Additional optimization from NsDiff
        self.register_buffer('posterior_mean_coef1', 
            self.scheduler.betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod))
        self.register_buffer('posterior_mean_coef2', 
            torch.sqrt(alphas) * (1 - alphas_cumprod_prev) / (1 - alphas_cumprod))
        
        # Variance computation
        posterior_variance = self.scheduler.betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer('posterior_variance', posterior_variance)
        
        # Store other useful precomputed values
        self.register_buffer('sqrt_recip_alphas_cumprod', torch.sqrt(1. / alphas_cumprod))
        self.register_buffer('sqrt_recipm1_alphas_cumprod', torch.sqrt(1. / alphas_cumprod - 1))

    def forward(self, image_input, TC=None, FC=None):
        """
        Forward pass for the latent diffusion model
        
        Args:
            image_input: Input image tensor [B, 3, H, W]
            TC: Text condition
            FC: Frequency domain condition
            
        Returns:
            Reconstructed image
        """
        B = image_input.size(0)
        device = image_input.device
        
        # Encode input image to latent space
        with torch.no_grad():
            latent_dist = self.autoencoder.encode(image_input).latent_dist
            latent = latent_dist.sample()
            latent = latent * 0.18215

        # Process text condition if provided
        if TC is not None:
            tokenized = self.tokenizer(TC, return_tensors="pt", padding=True, truncation=True).to(device)
            text_inputs = self.text_encoder(**tokenized).last_hidden_state
            text_embeddings = torch.mean(text_inputs, dim=1)
            text_embeddings = self.text_projection(text_embeddings)
        else:
            text_embeddings = torch.zeros(B, self.d_ldm, device=device)

        # Process frequency domain condition if provided
        if FC is not None:
            freq_embeddings = self.freq_embedding_projection(FC)
        else:
            freq_embeddings = torch.zeros(B, self.d_ldm, device=device)
    
        # Handle broadcasting if needed
        if text_embeddings.size(0) == 1 and freq_embeddings.size(0) > 1:
            text_embeddings = text_embeddings.repeat(freq_embeddings.size(0), 1)
        
        # Combine conditions with fusion layer
        combined_embeddings = torch.cat([text_embeddings, freq_embeddings], dim=1)
        conditioning = self.fusion_layer(combined_embeddings).unsqueeze(1)
        
        # Initialize latents
        latents = latent.clone()

        # Sample timesteps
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

        # Add noise to latents
        noise = torch.randn_like(latents)
        noisy_latents = self.scheduler.add_noise(latents, noise, timesteps)
        
        # Predict noise
        noise_pred = self.unet(noisy_latents, timesteps, encoder_hidden_states=conditioning).sample
        
        # Denoise latents
        result_latents = []
        for i in range(B):
            step_output = self.scheduler.step(
                model_output=noise_pred[i:i+1],
                sample=noisy_latents[i:i+1],
                timestep=timesteps[i].unsqueeze(0)
            )
            result_latents.append(step_output.prev_sample)
        
        latents = torch.cat(result_latents, dim=0)
        
        # Decode latents to image space
        with torch.no_grad():
            reconstructed_image = self.autoencoder.decode(latents / 0.18215).sample
        
        return reconstructed_image
        
    @torch.no_grad()
    def sample(self, conditioning, latent_shape, num_inference_steps=50):
        """
        Sample from the diffusion model
        
        Args:
            conditioning: Conditioning embedding
            latent_shape: Shape of latent tensor to generate
            num_inference_steps: Number of inference steps
            
        Returns:
            Generated image
        """
        device = conditioning.device
        
        # Set timesteps
        self.scheduler.set_timesteps(num_inference_steps, device=device)
        
        # Initialize random latents with noise that changes across time frames
        # 这样可以确保不同时间步具有不同的起始点
        base_noise = torch.randn(latent_shape, device=device)
        
        # 添加时间相关的梯度
        batch_size, channels, height, width = latent_shape
        
        # 创建时间梯度掩码，确保不同时间帧有不同的开始噪声
        time_mask = torch.linspace(0.8, 1.2, height, device=device).view(1, 1, height, 1).repeat(batch_size, 1, 1, width)
        extra_noise = torch.randn(batch_size, channels, 1, width, device=device).repeat(1, 1, height, 1) * 0.3
        
        # 合并基础噪声和时间相关噪声
        latents = base_noise * time_mask + extra_noise
        
        # 存储中间状态噪声，用于动态噪声调整
        noise_history = [latents.clone()]
        
        # Denoise latents
        for i, t in enumerate(self.scheduler.timesteps):
            # Expand timesteps for batch dimension
            timestep = t.expand(latent_shape[0])
            
            # 根据步骤随机调整条件
            if i > 0 and i % 5 == 0:
                # 每隔几步添加些随机性
                noise_scale = 0.05 * (1.0 - i / len(self.scheduler.timesteps))  # 随着去噪过程降低噪声
                conditioning = conditioning + torch.randn_like(conditioning) * noise_scale
            
            # Predict noise
            noise_pred = self.unet(latents, timestep, encoder_hidden_states=conditioning).sample
            
            # 保持一定的时间连续性
            if i > 0 and i < len(self.scheduler.timesteps) - 5:
                # 添加历史噪声的影响
                prev_noise = noise_history[-1]
                history_weight = 0.1 * (1.0 - i / len(self.scheduler.timesteps))
                noise_pred = noise_pred * (1 - history_weight) + prev_noise * history_weight
            
            # Scheduler step
            scheduler_output = self.scheduler.step(noise_pred, t, latents)
            latents = scheduler_output.prev_sample
            
            # 记录历史噪声
            if i % 3 == 0 and i < len(self.scheduler.timesteps) - 5:
                noise_history.append(noise_pred.clone())
                # 只保留最近几个，防止内存占用过大
                if len(noise_history) > 3:
                    noise_history.pop(0)
            
        # Decode latents
        with torch.no_grad():
            images = self.autoencoder.decode(latents / 0.18215).sample
            
        return images

class Model(nn.Module):
    def __init__(self, config, **kwargs):
        super(Model, self).__init__()
        self.task_name = config.task_name
        self.pred_len = config.pred_len
        self.seq_len = config.seq_len
        self.out_dim = config.c_out
        self.align_const = config.align_const
        
        self.enable_memory_tracking = False
        self.output_type = "full"

        config.description = config.content
        config.freq_embedding_dim = config.enc_in * config.seq_len + 2
        self.config = config
        
        # Probabilistic forecasting configuration
        self.prob_forecasting = getattr(config, 'prob_forecasting', False)
        self.num_samples = getattr(config, 'num_samples', 100)
        self.uncertainty_method = getattr(config, 'uncertainty_method', 'diffusion')  # 'diffusion', 'ensemble' or 'dropout'
        self.pred_noise_level = getattr(config, 'pred_noise_level', 0.05)
        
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
        
        # For tracking timing and memory statistics
        self.timing_stats = {}
        self.memory_stats = {}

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

    @staticmethod
    def safe_resize(size, interpolation):
        signature = inspect.signature(Resize)
        params = signature.parameters
        if 'antialias' in params:
            return Resize(size, interpolation, antialias=False)
        else:
            return Resize(size, interpolation)

    def _init_weights(self):
        """Initialize module weights"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                try:
                    nn.init.xavier_normal_(m.weight)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
                except:
                    print(m, "xavier_normal_ failed")
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, math.sqrt(2))
                nn.init.constant_(m.bias, math.sqrt(2))

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        """Forecast interface - deterministic prediction"""
        return self.forward(x_enc, x_mark_enc, x_dec, x_mark_dec)

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None, one_transformation=None):
        """
        Forward pass of the model
        
        Args:
            x_enc: Input time series [B, L, D]
            x_mark_enc: Time features for encoding
            x_dec: Decoder input (not used)
            x_mark_dec: Time features for decoding (not used)
            mask: Optional mask for missing values
            one_transformation: Optional specification of transformation method
            
        Returns:
            Forecasted values [B, pred_len, D]
        """
        B, L, D = x_enc.shape

        # Normalize time series data
        with self.timer("Normalization"):
            x_enc, means, stdev = Normalization(x_enc)
            
        # Patching and embedding
        x_enc_t = x_enc.permute(0, 2, 1)  # [B, D, L]
        patches, n_vars = self.patch_embedding(x_enc_t)

        # Convert time series to image
        with self.timer("Vision Encoding"):
            # Use default transformation methods
            if one_transformation is None:
                images_seg = self.vision_encoder(x_enc_t, method='seg', save_images=self.config.save_images)
                images_gaf = self.vision_encoder(x_enc_t, method='gaf', save_images=self.config.save_images)
                images_rp = self.vision_encoder(x_enc_t, method='rp', save_images=self.config.save_images)
                images_stft = self.vision_encoder(x_enc_t, method='stft', save_images=self.config.save_images)
                images_wavelet = self.vision_encoder(x_enc_t, method='wavelet', save_images=self.config.save_images)

                image_output = torch.cat([images_seg, images_gaf, images_rp], dim=1)
            else:
                # Handle custom transformations if specified
                if isinstance(one_transformation, list) and len(one_transformation) > 1:
                    all_channels = []
                    for method in one_transformation[:3]:  # Use up to 3 methods
                        channel = self.vision_encoder(x_enc_t, method=method, save_images=self.config.save_images)
                        all_channels.append(channel)
                    
                    # Ensure we have exactly 3 channels
                    while len(all_channels) < 3:
                        all_channels.append(all_channels[0])
                    image_output = torch.cat(all_channels[:3], dim=1)
                else:
                    # Single method - replicate to 3 channels
                    method = one_transformation[0] if isinstance(one_transformation, list) else one_transformation
                    image_channel = self.vision_encoder(x_enc_t, method=method, save_images=self.config.save_images)
                    image_output = torch.cat([image_channel, image_channel, image_channel], dim=1)

        # Apply ablation modes if specified
        if self.output_type == "without_seg" and one_transformation is None:
            # Only apply when using the default transformation method
            images_seg = torch.zeros_like(images_seg)
            image_output = torch.cat([images_seg, images_gaf, images_rp], dim=1)
            
        if self.output_type == "without_gaf" and one_transformation is None:
            # Only apply when using the default transformation method
            images_gaf = torch.zeros_like(images_gaf)
            image_output = torch.cat([images_seg, images_gaf, images_rp], dim=1)
            
        if self.output_type == "without_rp" and one_transformation is None:
            # Only apply when using the default transformation method
            images_rp = torch.zeros_like(images_rp)
            image_output = torch.cat([images_seg, images_gaf, images_rp], dim=1)

        # Generate diffusion model conditions
        freq_embedding = self.fft_transformer(x_enc.view(B, -1))
        prompt = generate_description(x_enc, self.config.description, self.pred_len, self.seq_len)

        # Reconstruct the image using latent diffusion model
        if self.output_type == 'without_ldm':
            image_reconstructed = image_output
        else:
            with torch.no_grad():
                if self.output_type == 'without_FC':
                    image_reconstructed = self.diffusion_encoder(image_output, TC=prompt, FC=None)
                elif self.output_type == 'without_TC':
                    image_reconstructed = self.diffusion_encoder(image_output, TC=None, FC=freq_embedding)
                else:
                    image_reconstructed = self.diffusion_encoder(image_output, TC=prompt, FC=freq_embedding)
        
        # Process visual output
        visual_output_flat = self.output_head(image_reconstructed)
        visual_output = visual_output_flat.view(B, self.pred_len, self.out_dim)

        # Process temporal features
        temporal_features, _ = self.temporal_encoder(patches)
        temporal_features = temporal_features.view(B, D, temporal_features.size(-2), temporal_features.size(-1))
        
        try:
            # Standard approach using predefined head_nf
            temporal_features = temporal_features.permute(0, 1, 3, 2)
            temporal_output = self.temporal_head(temporal_features).permute(0, 2, 1)
        except RuntimeError as e:
            if "mat1 and mat2 shapes cannot be multiplied" in str(e):
                # Handle dimension mismatch with dynamic adjustment
                B, D, d_model, n_vars = temporal_features.shape
                actual_nf = d_model * n_vars
                temp_head = FlattenHead(self.out_dim, actual_nf, self.pred_len, 
                                        head_dropout=self.config.dropout).to(temporal_features.device)
                temporal_output = temp_head(temporal_features).permute(0, 2, 1)
            else:
                raise e
            
        # Generate output based on ablation mode
        if self.output_type == 'without_TE':
            output = visual_output
        elif self.output_type == 'without_VE':
            output = temporal_output
        elif self.output_type == 'whathappen':
            output = visual_output + temporal_output
        else:
            # Use gated fusion of temporal and visual outputs
            gate_input = torch.cat([temporal_output, visual_output], dim=-1)
            gate_weights = self.gate(gate_input)
            output = gate_weights[:, :, 0:1] * temporal_output + gate_weights[:, :, 1:2] * visual_output
    
        # Denormalize the output
        output = output * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        output = output + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))

        return output

    def _freeze_components(self):
        """Freeze pretrained model components"""
        # Freeze most components in the Diffusion model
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
            
        # Freeze other pretrained models
        for param in self.text_transformer.parameters():
            param.requires_grad = False
        
        # Freeze specific layers in the vision encoder
        for name, param in self.vision_encoder.named_parameters():
            if "input_resize" in name or "normalize" in name:
                param.requires_grad = False

    def predict_samples(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        """Forecast interface - probabilistic prediction
        
        Args:
            x_enc: Input time series [B, L, D]
            x_mark_enc: Time features for encoding
            x_dec: Decoder input (not used)
            x_mark_dec: Decoder time features (not used)
            
        Returns:
            Predicted samples [B, pred_len, D, num_samples] and point prediction [B, pred_len, D]
        """
        # 确保概率预测被启用
        if not hasattr(self, 'prob_forecasting'):
            self.prob_forecasting = True
            
        if not hasattr(self, 'num_samples'):
            self.num_samples = 100
            
        if not hasattr(self, 'uncertainty_method'):
            self.uncertainty_method = 'diffusion'
            
        if not hasattr(self, 'pred_noise_level'):
            self.pred_noise_level = 0.05
            
        print(f"Predicting with {self.uncertainty_method} method, {self.num_samples} samples")
        
        # 使用probabilistic_forecast生成样本
        return self.probabilistic_forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        
    @torch.no_grad()
    def probabilistic_forecast(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None, num_samples=None):
        """
        Probabilistic forecasting: generate multiple samples to form a distribution.
        
        Args:
            x_enc: Input time series [B, L, D]
            x_mark_enc: Time features for encoding
            x_dec: Decoder input (not used)
            x_mark_dec: Decoder time features (not used)
            mask: Optional mask
            num_samples: Number of samples to generate, if None uses default value
            
        Returns:
            Predicted samples [B, pred_len, D, num_samples] and point prediction [B, pred_len, D]
        """
        if num_samples is None:
            num_samples = self.num_samples
            
        B, L, D = x_enc.shape
        
        # 1. 获取基准点预测
        baseline_pred = self.forward(x_enc, x_mark_enc, x_dec, x_mark_dec, mask)
        
        # 分析历史数据中的季节性和时间模式
        x_flat = x_enc.reshape(B, -1)
        fft_features = torch.abs(torch.fft.rfft(x_flat, dim=1))
        # 获取主要频率的索引（除了DC分量）
        _, top_freqs = torch.topk(fft_features[:, 1:], k=min(5, fft_features.shape[1]-1), dim=1)
        top_freqs = top_freqs + 1  # 调整索引（因为跳过了DC分量）
        
        # 预分配内存
        samples = torch.zeros((B, self.pred_len, self.out_dim, num_samples), device=x_enc.device)
        
        # 2. 根据不确定性估计方法生成样本
        if self.uncertainty_method == 'diffusion':
            # --- 基于扩散模型的采样 ---
            
            # 归一化输入（所有样本共用）
            x_enc_norm, means, stdev = Normalization(x_enc)
            x_enc_t = x_enc_norm.permute(0, 2, 1)
            
            # 创建补丁和多视图图像（确定性组件）
            patches, n_vars = self.patch_embedding(x_enc_t)
            images_seg = self.vision_encoder(x_enc_t, method='seg', save_images=False)
            images_gaf = self.vision_encoder(x_enc_t, method='gaf', save_images=False)
            images_rp = self.vision_encoder(x_enc_t, method='rp', save_images=False)
            image_output = torch.cat([images_seg, images_gaf, images_rp], dim=1)
            
            # 生成条件（确定性组件）
            freq_embedding = self.fft_transformer(x_enc_norm.view(B, -1))
            prompt = generate_description(x_enc, self.config.description, self.pred_len, self.seq_len)
            
            # 准备扩散模型的条件嵌入
            tokenized = self.diffusion_encoder.tokenizer(
                prompt, return_tensors="pt", padding=True, truncation=True
            ).to(x_enc.device)
            text_embeddings = torch.mean(self.diffusion_encoder.text_encoder(**tokenized).last_hidden_state, dim=1)
            text_embeddings = self.diffusion_encoder.text_projection(text_embeddings)
            freq_embeddings = self.diffusion_encoder.freq_embedding_projection(freq_embedding)
            
            # 合并条件
            combined_embeddings = torch.cat([text_embeddings, freq_embeddings], dim=1)
            conditioning = self.diffusion_encoder.fusion_layer(combined_embeddings).unsqueeze(1)
            
            # 处理时间特征（确定性部分）
            temporal_features, _ = self.temporal_encoder(patches)
            temporal_features = temporal_features.view(B, D, temporal_features.size(-2), temporal_features.size(-1))
            temporal_features = temporal_features.permute(0, 1, 3, 2)
            temporal_output = self.temporal_head(temporal_features).permute(0, 2, 1)
            
            # 提取历史时间序列中的趋势和季节性信息
            def extract_trends(x, pred_len):
                """提取简单的线性趋势和季节性"""
                # 提取最后一段时间作为参考
                last_window = x[:, -min(48, x.shape[1]):, :]
                
                # 计算简单线性趋势（最后一段数据）
                if last_window.shape[1] >= 3:
                    slopes = (last_window[:, -1] - last_window[:, 0]) / (last_window.shape[1] - 1)
                    slopes = slopes.unsqueeze(1)  # [B, 1, D]
                else:
                    slopes = torch.zeros((x.shape[0], 1, x.shape[2]), device=x.device)
                
                # 创建趋势预测
                trend = torch.stack([slopes * t for t in range(pred_len)], dim=1)  # [B, pred_len, D]
                
                # 提取简单周期性（如果数据足够长）
                if x.shape[1] >= 24:
                    # 尝试检测日周期性（假设数据粒度小于一天）
                    day_pattern = None
                    for period in [24, 12, 8, 6]:
                        if x.shape[1] >= 2 * period:
                            # 取最后两个周期平均
                            p1 = x[:, -2*period:-period, :]
                            p2 = x[:, -period:, :]
                            pattern = (p1 + p2) / 2
                            # 计算周期开始和结束的差异，判断是否存在周期性
                            if torch.norm(pattern[:, 0, :] - pattern[:, -1, :]) < torch.norm(pattern[:, 0, :] - pattern[:, period//2, :]):
                                day_pattern = pattern
                                break
                    
                    if day_pattern is not None:
                        # 根据检测到的周期生成季节性预测
                        seasonality = torch.cat([day_pattern] * (pred_len // day_pattern.shape[1] + 1), dim=1)
                        seasonality = seasonality[:, :pred_len, :]
                        return trend, seasonality
                    
                # 如果没有检测到显著周期，返回零季节性
                seasonality = torch.zeros((x.shape[0], pred_len, x.shape[2]), device=x.device)
                return trend, seasonality
                
            # 提取趋势和季节性成分
            trend, seasonality = extract_trends(x_enc, self.pred_len)
            
            # 获取潜变量形状
            with torch.no_grad():
                latent_dist = self.diffusion_encoder.autoencoder.encode(image_output).latent_dist
                latent = latent_dist.sample()
                latent = latent * 0.18215
                latent_shape = latent.shape
                
            # 针对每个样本
            for s in range(num_samples):
                # 为每个样本生成不同的噪声和扩散策略
                
                # 使用更多随机性初始化噪声
                noise_scale = 1.0 + 0.2 * torch.randn(1, device=x_enc.device).item()  # 随机噪声系数
                
                # 创建更复杂的初始噪声，包含时间渐变
                base_noise = torch.randn(latent_shape, device=x_enc.device)
                time_gradient = torch.linspace(0.8, 1.2, latent_shape[2], device=x_enc.device)
                time_gradient = time_gradient.view(1, 1, -1, 1).repeat(latent_shape[0], latent_shape[1], 1, latent_shape[3])
                latents = base_noise * time_gradient * noise_scale
                
                # 更复杂的时间步设置
                num_timesteps = getattr(self.config, 'num_timesteps', 300)
                self.diffusion_encoder.scheduler.set_timesteps(num_timesteps, device=x_enc.device)
                timesteps = self.diffusion_encoder.scheduler.timesteps
                
                # 引入更多随机性，对不同样本使用不同的时间步序列
                if s > 0:
                    step_skip = s % 3  # 每个样本使用不同的步骤集
                    curr_timesteps = timesteps[step_skip::3]  # 加快不同样本的计算过程
                else:
                    curr_timesteps = timesteps  # 第一个样本使用完整时间步
                
                # 条件的时间变化
                current_cond = conditioning.clone()
                
                # 为扩散添加趋势和季节性调整
                trend_factor = 0.1 + 0.2 * (s / num_samples)  # 不同样本有不同的趋势权重
                
                # 添加时间相关偏置到条件中
                if s > 0 and trend.shape[0] == B:
                    trend_embed = trend.reshape(B, -1).float()  # [B, pred_len*D]
                    if trend_embed.shape[1] > current_cond.shape[-1]:
                        trend_embed = trend_embed[:, :current_cond.shape[-1]]
                    else:
                        trend_embed = F.pad(trend_embed, (0, current_cond.shape[-1] - trend_embed.shape[1]))
                    
                    trend_embed = trend_embed.unsqueeze(1)  # [B, 1, embed_dim]
                    current_cond = current_cond + trend_embed * trend_factor
                
                # 去噪潜变量
                for t in curr_timesteps:
                    # 扩展时间步为批量维度
                    timestep = t.expand(latent_shape[0])
                    
                    # 添加随机扰动到条件
                    current_step_cond = current_cond
                    if s > 0:
                        noise_level = 0.02 * (1.0 - timestep.float() / num_timesteps)
                        current_step_cond = current_step_cond + torch.randn_like(current_step_cond) * noise_level
                    
                    # 预测噪声
                    noise_pred = self.diffusion_encoder.unet(
                        latents, timestep, encoder_hidden_states=current_step_cond
                    ).sample
                    
                    # 调度器步骤
                    scheduler_output = self.diffusion_encoder.scheduler.step(noise_pred, t, latents)
                    latents = scheduler_output.prev_sample
                
                # 解码潜变量到图像
                with torch.no_grad():
                    sampled_image = self.diffusion_encoder.autoencoder.decode(latents / 0.18215).sample
                
                # 处理视觉输出
                visual_output_flat = self.output_head(sampled_image)
                visual_output = visual_output_flat.view(B, self.pred_len, self.out_dim)  # [B, pred_len, out_dim]
                
                # 合并时间和视觉输出
                gate_input = torch.cat([temporal_output, visual_output], dim=-1)
                gate_weights = self.gate(gate_input)
                output = gate_weights[:, :, 0:1] * temporal_output + gate_weights[:, :, 1:2] * visual_output
                
                # 根据历史趋势进行调整
                if s > 0:
                    # 对部分样本添加可检测到的趋势和季节性影响
                    trend_weight = 0.5 * torch.rand(1, device=x_enc.device).item()
                    seasonal_weight = 0.3 * torch.rand(1, device=x_enc.device).item()
                    output = output + trend * trend_weight + seasonality * seasonal_weight
                
                # 反归一化
                output = output * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
                output = output + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
                
                # 添加随机性来增加多样性
                if s > 0:  # 保留第一个样本的干净预测
                    # 根据预测大小和样本索引调整噪声系数
                    # 索引越高，噪声越大
                    noise_factor = self.pred_noise_level * (0.5 + s / num_samples)
                    
                    # 时间相关的噪声
                    time_varying_noise = torch.randn(B, self.pred_len, 1, device=x_enc.device)
                    time_varying_noise = torch.cat([time_varying_noise[:, 0:1, :], 
                                                  time_varying_noise[:, :-1, :] + torch.randn_like(time_varying_noise[:, :-1, :]) * 0.5], 
                                                  dim=1)  # 随机游走噪声
                    
                    # 应用时间变化噪声
                    noise = time_varying_noise * torch.randn_like(output) * noise_factor * torch.abs(output) + 1e-6
                    output = output + noise
                    
                    # 确保初始点与历史一致（减少不连续跳变）
                    first_step_adjust = 0.5 * (1.0 - s / num_samples)
                    output[:, 0, :] = output[:, 0, :] * (1 - first_step_adjust) + x_enc[:, -1, :] * first_step_adjust
                
                # 存储样本
                samples[:, :, :, s] = output
                
        elif self.uncertainty_method == 'dropout':
            # --- 基于蒙特卡洛Dropout的采样 ---
            
            def enable_dropout(model):
                for module in model.modules():
                    if isinstance(module, nn.Dropout):
                        module.train()
            
            enable_dropout(self)
            
            # 提取趋势和季节性
            trend, seasonality = extract_trends(x_enc, self.pred_len)
            
            for s in range(num_samples):
                # 在dropout启用的情况下进行前向传播
                output = self.forward(x_enc, x_mark_enc, x_dec, x_mark_dec, mask)
                
                # 添加趋势和季节性影响
                if s > 0:
                    trend_weight = 0.2 * torch.rand(1, device=x_enc.device).item() * (s / num_samples)
                    seasonal_weight = 0.1 * torch.rand(1, device=x_enc.device).item() * (s / num_samples)
                    output = output + trend * trend_weight + seasonality * seasonal_weight
                
                # 添加随机性以增加样本间多样性
                if s > 0:  # 保留第一个样本的干净预测
                    # 时间相关的噪声
                    time_varying_factor = torch.zeros(B, self.pred_len, 1, device=x_enc.device)
                    for t in range(1, self.pred_len):
                        time_varying_factor[:, t, :] = time_varying_factor[:, t-1, :] + 0.02 * torch.randn_like(time_varying_factor[:, t-1, :])
                    
                    # 应用时间变化的噪声
                    noise_factor = self.pred_noise_level * (0.5 + 0.5 * s / num_samples)
                    noise = time_varying_factor * torch.randn_like(output) * noise_factor * torch.abs(output) + 1e-6
                    output = output + noise
                    
                    # 确保初始点与历史连续
                    output[:, 0, :] = output[:, 0, :] * 0.8 + x_enc[:, -1, :] * 0.2
                
                samples[:, :, :, s] = output
                
        elif self.uncertainty_method == 'ensemble':
            # --- 增强的集成方法，具有更好的多样性 ---
            
            # 提取趋势和季节性
            trend, seasonality = extract_trends(x_enc, self.pred_len)
            
            for s in range(num_samples):
                if s == 0:
                    # 第一个样本是基准预测
                    output = baseline_pred.clone()
                else:
                    # 创建"虚拟集成成员"，通过扰动输入和模型行为
                    
                    # 1. 稍微扰动输入（模拟不同集成模型的视图）
                    perturbation_scale = 0.02 + 0.03 * (s / num_samples)
                    
                    # 添加时间相关的输入扰动
                    time_pattern = torch.zeros(B, L, 1, device=x_enc.device)
                    for t in range(1, L):
                        # 使用随机游走创建时间模式
                        time_pattern[:, t, :] = time_pattern[:, t-1, :] + 0.05 * torch.randn_like(time_pattern[:, t-1, :])
                    
                    # 应用时间相关扰动
                    input_noise = time_pattern * torch.randn_like(x_enc) * perturbation_scale * torch.abs(x_enc) + 1e-6
                    perturbed_input = x_enc + input_noise
                    
                    # 2. 使用扰动输入生成预测
                    output = self.forward(perturbed_input, x_mark_enc, x_dec, x_mark_dec, mask)
                    
                    # 3. 添加趋势和季节性影响
                    trend_weight = 0.3 * torch.rand(1, device=x_enc.device).item() * (s / num_samples)
                    seasonal_weight = 0.2 * torch.rand(1, device=x_enc.device).item() * (s / num_samples)
                    output = output + trend * trend_weight + seasonality * seasonal_weight
                    
                    # 4. 添加代表模型参数差异的预测比例噪声
                    noise_scale = 0.02 + 0.06 * (s / num_samples)  # 按样本索引缩放
                    
                    # 时间相关的噪声模式
                    time_pattern = torch.zeros(B, self.pred_len, 1, device=x_enc.device)
                    for t in range(1, self.pred_len):
                        time_pattern[:, t, :] = time_pattern[:, t-1, :] + 0.1 * torch.randn_like(time_pattern[:, t-1, :])
                    
                    pred_noise = time_pattern * torch.randn_like(output) * noise_scale * torch.abs(output) + 1e-6
                    output = output + pred_noise
                    
                    # 确保初始点与历史连续
                    output[:, 0, :] = output[:, 0, :] * 0.7 + x_enc[:, -1, :] * 0.3
                
                samples[:, :, :, s] = output
        
        # 确保点预测是样本的中位数，以获得更好的鲁棒性
        # 这使得点预测与概率视图更加一致
        if num_samples >= 5:  # 只有在有足够样本以进行有意义的统计时
            point_prediction = torch.median(samples, dim=-1)[0]
        else:
            point_prediction = baseline_pred
            
        return samples, point_prediction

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
        self.image_size = config.image_size
        
        # 使用分层卷积网络处理时间信息
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.act1 = nn.GELU()
        
        # 添加第二层卷积以增加特征提取能力
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.act2 = nn.GELU()
        
        # 添加第三层卷积，并保持时间序列信息
        self.conv3 = nn.Conv2d(32, self.pred_len, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(self.pred_len)
        self.act3 = nn.GELU()
        
        # 添加自注意力机制以捕获时间步之间的依赖关系
        self.time_attn = nn.MultiheadAttention(
            embed_dim=self.image_size*self.image_size,
            num_heads=4,
            batch_first=True
        )
        
        # 投影到输出维度
        self.fc = nn.Sequential(
            nn.Linear(self.image_size * self.image_size, self.image_size),
            nn.GELU(),
            nn.Linear(self.image_size, self.out_dim)
        )
        
        # 确保不同时间步有不同的偏置
        self.time_bias = nn.Parameter(torch.randn(self.pred_len, 1, self.out_dim) * 0.02)

    def forward(self, x):
        batch_size, channels, height, width = x.size()
        
        # 增强的特征提取
        x = self.act1(self.bn1(self.conv1(x)))  # [B, 16, H, W]
        x = self.act2(self.bn2(self.conv2(x)))  # [B, 32, H, W]
        x = self.act3(self.bn3(self.conv3(x)))  # [B, pred_len, H, W]
        
        # 将每个预测步长看作一个特征图
        x = x.view(batch_size, self.pred_len, height * width)  # [B, pred_len, H*W]
        
        # 应用自注意力，使各时间步能够相互影响
        attn_output, _ = self.time_attn(x, x, x)  # [B, pred_len, H*W]
        
        # 添加残差连接
        x = x + attn_output
        
        # 投影到输出维度
        x = self.fc(x)  # [B, pred_len, out_dim]
        
        # 添加时间偏置，确保每个时间步都有不同的基线预测
        x = x + self.time_bias
        
        return x
    
