import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.fft import rfft, fft

class FFTTransformer(nn.Module):
    def __init__(self, config=None):
        super(FFTTransformer, self).__init__()
        self.config = config
        self.register_buffer('window', None)
        
        self.enable_learnable_filter = True
        if self.enable_learnable_filter:
            self.freq_filter = nn.Parameter(torch.ones(1, 1))
            self.phase_shift = nn.Parameter(torch.zeros(1, 1))
        self.freq_proj = None
        if config and hasattr(config, 'enc_in') and hasattr(config, 'seq_len'):
            freq_dim = config.enc_in * config.seq_len
            self.freq_proj = nn.Sequential(
                nn.Linear(freq_dim, freq_dim // 2),
                nn.GELU(),
                nn.Linear(freq_dim // 2, freq_dim)
            )

    def forward(self, x):
        if x.dim() == 3:
            x = x.reshape(x.shape[0], -1)
            
        if self.window is None or self.window.size(-1) != x.size(-1):
            self.window = torch.hamming_window(x.size(-1), device=x.device)
        x_windowed = x * self.window
        x_fft = rfft(x_windowed, dim=1)
        if self.enable_learnable_filter:
            magnitude = torch.abs(x_fft) * torch.sigmoid(self.freq_filter)
            phase = torch.angle(x_fft) + self.phase_shift
            x_fft = magnitude * torch.exp(1j * phase)
        real_part = x_fft.real
        imag_part = x_fft.imag
        magnitude = torch.abs(x_fft)
        mag_mean = torch.mean(magnitude, dim=-1, keepdim=True)
        mag_std = torch.std(magnitude, dim=-1, keepdim=True)
        freq_features = torch.cat([real_part, imag_part, mag_mean, mag_std], dim=-1)
        if self.freq_proj is not None and freq_features.shape[-1] == self.freq_proj[0].in_features:
            freq_features = self.freq_proj(freq_features)
        
        return freq_features