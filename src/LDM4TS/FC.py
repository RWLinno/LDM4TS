import torch
import torch.nn as nn
from torch.fft import rfft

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