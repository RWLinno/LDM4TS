import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import einops
import inspect
import time
from PIL import Image
from torchvision.transforms import Resize
import pywt
import matplotlib.cm as cm
import os

class TimeSeriesPixelEncoder(nn.Module):
    def __init__(self, config):
        super(TimeSeriesPixelEncoder, self).__init__()
        self.image_size = config.image_size
        self.periodicity = config.periodicity
        self.interpolation = config.interpolation
        self.save_debug_images = getattr(config, 'save_debug_images', False)

        self.gaf_method = getattr(config, 'gaf_method', 'summation')
        
        self.rp_threshold = getattr(config, 'rp_threshold', 'point')
        self.rp_percentage = getattr(config, 'rp_percentage', 10)
        
        self.stft_window_size = getattr(config, 'stft_window_size', 128)
        self.stft_hop_length = getattr(config, 'stft_hop_length', 32)
        self.use_log_scale = getattr(config, 'use_log_scale', True)
        
        self.wavelet_type = getattr(config, 'wavelet_type', 'morl')
        
        self.use_mel = getattr(config, 'use_mel', False)
        self.num_filters = getattr(config, 'num_filters', 32)
        
        self.mtf_downsample_threshold = getattr(config, 'mtf_downsample_threshold', 256)
        self.use_fast_mode = getattr(config, 'use_fast_mode', False)
        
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
        """Min-max normalization with stable numerical handling"""
        if x.numel() == 0:
            return torch.zeros_like(x)
            
        x_min = x.min()
        x_max = x.max()
        
        if x_max - x_min < eps:
            return torch.zeros_like(x)
        return (x - x_min) / (x_max - x_min + eps)

    def segmentation(self, x):
        """Convert time series to segmented image representation"""
        B, L, D = x.shape
        x = einops.rearrange(x, 'b s d -> b d s')
        pad_left = 0
        if L % self.periodicity != 0:
            pad_left = self.periodicity - L % self.periodicity
        x_pad = F.pad(x, (pad_left, 0), mode='replicate')
        
        x_2d = einops.rearrange(
            x_pad,
            'b d (p f) -> b d f p',
            p=x_pad.size(-1) // self.periodicity,
            f=self.periodicity
        )
        
        x_resize = F.interpolate(
            x_2d,
            size=(self.image_size, self.image_size),
            mode='bilinear',
            align_corners=False
        )
        
        x_channels = torch.zeros(B, D, 1, self.image_size, self.image_size, device=x.device)
        
        for i in range(D):
            channel = x_resize[:, i:i+1]
            channel = self.normalize_minmax(channel)
            x_channels[:, i] = channel
        
        x_combined = torch.mean(x_channels, dim=1)
        
        grid_size = self.image_size // 8
        grid_mask = torch.ones_like(x_combined)
        grid_mask[:, :, ::grid_size] = 0.95
        grid_mask[:, :, :, ::grid_size] = 0.95
        x_combined = x_combined * grid_mask
        
        return x_combined

    def gramian_angular_field(self, x):
        """Convert time series to Gramian Angular Field images"""
        B, L, D = x.shape
        
        x_norm = self.normalize_minmax(x) * 2 - 1 
        theta = torch.arccos(x_norm.clamp(-1 + 1e-6, 1 - 1e-6))
        gaf = torch.zeros(B, D, L, L, device=x.device)
        
        for b in range(B):
            for d in range(D):
                angle_i = theta[b, :, d].unsqueeze(1)
                angle_j = theta[b, :, d].unsqueeze(0)
                
                if self.gaf_method == 'summation':
                    gaf_matrix = torch.cos(angle_i + angle_j)
                else:
                    gaf_matrix = torch.sin(angle_i - angle_j)
                    
                gaf[b, d] = self.normalize_minmax(gaf_matrix)
        
        gaf = gaf.mean(dim=1, keepdim=True)
        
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
        
        for b in range(B):
            x_b = x[b]
            x_i = x_b.unsqueeze(1)
            x_j = x_b.unsqueeze(0)
            
            distances = torch.norm(x_i - x_j, dim=2)
            
            if self.rp_threshold == 'point':
                threshold = torch.quantile(distances, self.rp_percentage / 100.0)
                binary_matrix = (distances <= threshold).float()
                rp[b, 0] = binary_matrix
            elif self.rp_threshold == 'distance':
                threshold = self.rp_percentage / 100.0
                binary_matrix = (distances <= threshold).float()
                rp[b, 0] = binary_matrix
            else:
                sigma = torch.std(distances)
                rp[b, 0] = torch.exp(-distances**2 / (2 * sigma**2))
        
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
        
        wavelet_type = self.wavelet_type
        
        scales = torch.logspace(0, np.log10(L/2), 32, base=10, device=x.device)
        
        scalograms = torch.zeros(B, D, int(len(scales)), L, device=x.device)
        
        for b in range(B):
            for d in range(D):
                ts = self.normalize_minmax(x[b, :, d])
                
                ts_np = ts.cpu().numpy()
                
                try:
                    coeffs, _ = pywt.cwt(ts_np, scales.cpu().numpy(), wavelet_type)
                    
                    coeff_tensor = torch.tensor(coeffs, device=x.device)
                    
                    if self.use_log_scale:
                        coeff_tensor = torch.log1p(torch.abs(coeff_tensor))
                    else:
                        coeff_tensor = torch.abs(coeff_tensor)
                    
                    scalograms[b, d] = self.normalize_minmax(coeff_tensor)
                    
                except ImportError:
                    print("PyWavelets library not available, using simplified wavelet transform implementation")
                    
                    for i, scale in enumerate(scales):
                        scale_val = scale.item()
                        wavelet = torch.zeros(L, device=x.device)
                        
                        t = torch.arange(L, device=x.device)
                        center = L / 2
                        
                        sigma = scale_val
                        wavelet = torch.sin(2 * np.pi * t / scale_val) * torch.exp(-(t - center)**2 / (2 * sigma**2))
                        
                        wavelet = wavelet / torch.norm(wavelet)
                        
                        for j in range(L):
                            indices = torch.arange(L, device=x.device)
                            valid_idx = (indices >= 0) & (indices < L)
                            
                            if j + wavelet.shape[0] <= L:
                                scalograms[b, d, i, j] = torch.sum(ts[j:j+wavelet.shape[0]] * wavelet[valid_idx])
                            else:
                                overlap = L - j
                                scalograms[b, d, i, j] = torch.sum(ts[j:] * wavelet[:overlap])
                
                scalogram = scalograms[b, d]
                
                if scalogram.max() - scalogram.min() < 1e-6:
                    scalogram = scalogram + 0.1 * torch.rand_like(scalogram)
                
                scalogram = 0.2 + 0.8 * self.normalize_minmax(scalogram)
                
                scalograms[b, d] = scalogram
        
        scalograms = scalograms.mean(dim=1, keepdim=True)
        
        scalograms = F.interpolate(
            scalograms,
            size=(self.image_size, self.image_size),
            mode='bilinear',
            align_corners=False
        )
        
        scalograms = torch.clamp(scalograms, 0.05, 1.0)
        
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
        downsample_factor = 1
        if L > self.mtf_downsample_threshold and self.use_fast_mode:
            downsample_factor = L // self.mtf_downsample_threshold + 1
            effective_L = L // downsample_factor
            print(f"Downsampling time series from {L} to {effective_L} for MTF calculation")
        else:
            effective_L = L
        
        for b in range(B):
            for d in range(D):
                ts = self.normalize_minmax(x[b, :, d])

                if downsample_factor > 1:
                    ts = ts[::downsample_factor]
                    curr_L = len(ts)
                else:
                    curr_L = L
                
                bins = torch.linspace(0, 1, n_bins + 1, device=x.device)
                digitized = torch.zeros(curr_L, dtype=torch.long, device=x.device)
                
                for i in range(n_bins):
                    if i < n_bins - 1:
                        mask = (ts >= bins[i]) & (ts < bins[i + 1])
                    else:
                        mask = (ts >= bins[i])
                    digitized[mask] = i
                
                transitions = torch.zeros(n_bins, n_bins, device=x.device)
                
                for i in range(curr_L - 1):
                    transitions[digitized[i], digitized[i+1]] += 1
                
                row_sums = transitions.sum(dim=1, keepdim=True)
                row_sums[row_sums == 0] = 1
                transitions = transitions / row_sums
                
                i_indices = digitized.unsqueeze(1).expand(curr_L, curr_L)
                j_indices = digitized.unsqueeze(0).expand(curr_L, curr_L)
                
                mtf_small = transitions[i_indices, j_indices]
                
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
        
        mtf = mtf.mean(dim=1, keepdim=True)
        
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
        
        for i, img_tensor in enumerate(images):
            # Convert single channel image to colored image
            if img_tensor.shape[0] == 1:  # If single channel
                # Apply color map (viridis)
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