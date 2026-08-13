import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
import os
from functools import partial
from inspect import isfunction
from einops import rearrange, repeat
from torchvision.transforms import Resize
import inspect
from contextlib import contextmanager
import time
from transformers import BertModel, BertTokenizer
from diffusers import DDPMScheduler, DDIMScheduler, UNet2DConditionModel, AutoencoderKL

class Transpose(nn.Module):
    def __init__(self, *dims, contiguous=False): 
        super().__init__()
        self.dims, self.contiguous = dims, contiguous

    def forward(self, x):
        if self.contiguous: 
            return x.transpose(*self.dims).contiguous()
        else: 
            return x.transpose(*self.dims)

class MT2VEncoder(nn.Module):
    def __init__(self, config):
        super(MT2VEncoder, self).__init__()
        self.image_size = config.image_size
        self.periodicity = getattr(config, 'periodicity', max(4, config.seq_len // 16))
        self.interpolation = "bilinear"
        
    def normalize_minmax(self, x, eps=1e-8):
        x = x.float()
        x_min = x.min()
        x_max = x.max()
        if x_max - x_min < eps:
            return torch.zeros_like(x).float()
        return ((x - x_min) / (x_max - x_min + eps)).float()

    def segmentation(self, x):
        B, L, D = x.shape
        x = rearrange(x, 'b s d -> b d s')
        pad_left = 0
        if L % self.periodicity != 0:
            pad_left = self.periodicity - L % self.periodicity
        x_pad = F.pad(x, (pad_left, 0), mode='replicate')
        
        x_2d = rearrange(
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
        
        x_channels = []
        for i in range(D):
            channel = x_resize[:, i:i+1]
            channel = self.normalize_minmax(channel)
            x_channels.append(channel)
        
        x_combined = torch.mean(torch.stack(x_channels, dim=1), dim=1)
        
        grid_size = self.image_size // 8
        grid = torch.ones_like(x_combined)
        grid[:, :, ::grid_size] = 0.95 
        grid[:, :, :, ::grid_size] = 0.95 
        x_combined = x_combined * grid
        return x_combined

    def gramian_angular_field(self, x):
        B, L, D = x.shape
        x_norm = self.normalize_minmax(x) * 2 - 1
        theta = torch.arccos(x_norm.clamp(-1 + 1e-6, 1 - 1e-6))

        gaf = torch.zeros(B, D, L, L, device=x.device)
        for b in range(B):
            for d in range(D):
                cos_sum = torch.cos(theta[b, :, d].unsqueeze(0) + theta[b, :, d].unsqueeze(1))
                gaf[b, d] = self.normalize_minmax(cos_sum)
        
        gaf = gaf.mean(dim=1, keepdim=True)
        gaf = F.interpolate(gaf, size=(self.image_size, self.image_size),
                            mode='bilinear', align_corners=False)
        return gaf

    def recurrence_plot(self, x):
        B, L, D = x.shape
        rp = torch.zeros(B, 1, L, L, device=x.device)
    
        for b in range(B):
            x_i = x[b].unsqueeze(1)
            x_j = x[b].unsqueeze(0)
            distances = torch.norm(x_i - x_j, dim=2)
            rp[b, 0] = torch.exp(-distances**2 / 2)
        
        rp = self.normalize_minmax(rp)
        rp = F.interpolate(rp, size=(self.image_size, self.image_size),
                           mode='bilinear', align_corners=False)
        return rp

    def norm(self, x):
        x = x.float()
        x = x - x.min()
        x = x / (x.max() + 1e-6)
        return x.float()

    def forward(self, x, method='seg'):
        """
        Args:
            x: Input tensor [B, L, D]
            method: 'seg', 'gaf', 'rp'
        Returns:
            Tensor [B, C, image_size, image_size] where C=1
        """
        x = x.float()
        B, L, D = x.shape
        if method == 'seg':
            output = self.segmentation(x)
        elif method == 'gaf':
            output = self.gramian_angular_field(x)
        elif method == 'rp':
            output = self.recurrence_plot(x)
        else:
            raise ValueError(f"Unknown method: {method}. Choose from 'seg', 'gaf', 'rp'")
        
        output = self.norm(output)
        return output.float()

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
        x = x.float()
        if self.window is None or self.window.size(-1) != x.size(-1):
            self.window = torch.hann_window(x.size(-1), device=x.device).float()
        x = x * self.window
        x_fft = torch.fft.rfft(x, dim=1)
        return torch.cat([x_fft.real, x_fft.imag], dim=-1).float()

class ConvEncoder(nn.Module):
    def __init__(self, input_channels, latent_dim):
        super(ConvEncoder, self).__init__()
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, stride=2, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(256 * 4 * 4, latent_dim)
        self.ln = nn.LayerNorm(latent_dim)
        
    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.flatten(x)
        x = self.dropout(x)
        x = self.fc(x)
        x = self.ln(x)
        return x

class ConvDecoder(nn.Module):
    def __init__(self, latent_dim, output_channels, output_size):
        super(ConvDecoder, self).__init__()
        self.output_size = output_size
        self.fc = nn.Linear(latent_dim, 256 * 4 * 4)
        self.ln = nn.LayerNorm(256 * 4 * 4)
        self.dropout = nn.Dropout(0.2)
        
        self.deconv1 = nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1)
        self.bn1 = nn.BatchNorm2d(128)
        self.deconv2 = nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.deconv3 = nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1)
        self.bn3 = nn.BatchNorm2d(32)
        self.deconv4 = nn.ConvTranspose2d(32, output_channels, kernel_size=4, stride=2, padding=1)
        
    def forward(self, x):
        x = self.fc(x)
        x = self.ln(x)
        x = self.dropout(x)
        x = x.view(-1, 256, 4, 4)
        x = F.relu(self.bn1(self.deconv1(x)))
        x = F.relu(self.bn2(self.deconv2(x)))
        x = F.relu(self.bn3(self.deconv3(x)))
        x = torch.sigmoid(self.deconv4(x))
        return x

class DiffusionModel(nn.Module):
    def __init__(self, config):
        super(DiffusionModel, self).__init__()
        self.config = config
        self.beta_start = getattr(config, 'beta_start', 0.0001)
        self.beta_end = getattr(config, 'beta_end', 0.02)
        self.timesteps = getattr(config, 'timesteps', 20)
        self.device = config.device
        self.noise_scale = getattr(config, 'noise_scale', 0.3)
        
        # Use DDPM scheduler from diffusers
        self.scheduler = DDPMScheduler(
            beta_start=self.beta_start,
            beta_end=self.beta_end,
            beta_schedule="linear",
            num_train_timesteps=self.timesteps,
            clip_sample=True,
            prediction_type="epsilon"
        )
        
        self.encoder = ConvEncoder(3, config.latent_dim)
        self.decoder = ConvDecoder(config.latent_dim, 3, config.image_size)
        
        self.time_mlp = nn.Sequential(
            nn.Linear(config.latent_dim, config.latent_dim*4),
            nn.SiLU(),
            nn.LayerNorm(config.latent_dim*4),
            nn.Dropout(0.1),
            nn.Linear(config.latent_dim*4, config.latent_dim),
            nn.LayerNorm(config.latent_dim)
        )
        
        self.freq_encoder = nn.Sequential(
            nn.Linear(config.freq_dim, config.latent_dim),
            nn.LayerNorm(config.latent_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(config.latent_dim, config.latent_dim),
            nn.LayerNorm(config.latent_dim)
        )
        
        self.temporal_proj = nn.Linear(config.seq_len, config.pred_len)
        
    def get_timestep_embedding(self, timesteps, embedding_dim=256):
        half_dim = embedding_dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=self.device) * -emb)
        emb = timesteps[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        if embedding_dim % 2 == 1:
            emb = F.pad(emb, (0, 1, 0, 0))
        
        noise = torch.randn_like(emb) * 0.01
        emb = emb + noise
        return emb
    
    def forward_diffusion(self, x_0, t, noise=None):
        """Forward diffusion process"""
        noise = torch.randn_like(x_0) if noise is None else noise
        noisy_image = self.scheduler.add_noise(x_0, noise, t)
        return noisy_image, noise
    
    def reverse_diffusion(self, x_t, t, x_cond=None, freq_cond=None):
        x_t = x_t.float()
        t_embed = self.get_timestep_embedding(t, self.config.latent_dim)
        t_embed = self.time_mlp(t_embed)
        
        z = self.encoder(x_t)
        
        if freq_cond is not None:
            freq_cond = freq_cond.float()
            freq_embed = self.freq_encoder(freq_cond)
            z = z + freq_embed
            
        z = z + t_embed
        predicted = self.decoder(z)
        
        return predicted.float(), None
        
    def sample(self, shape, x_cond=None, freq_cond=None, sample_count=1):
        """Sampling function using DDPM scheduler"""
        device = self.device
        b = shape[0]
        
        # Draw the initial latent from the ambient RNG stream. Re-seeding here from a global
        # randint (as this previously did) discarded the caller's per-sample seed and made the
        # trajectory unreproducible (audit A10).
        img = torch.randn(shape, device=device).float()
        
        if freq_cond is not None:
            freq_cond = freq_cond.float()
        
        # Set timesteps for sampling
        self.scheduler.set_timesteps(self.timesteps, device=device)
        
        for i, t in enumerate(self.scheduler.timesteps):
            t_batch = t.repeat(b).to(device)
            
            img_mean, _ = self.reverse_diffusion(img, t_batch, x_cond, freq_cond)
            
            if i < len(self.scheduler.timesteps) - 1:
                noise = torch.randn_like(img_mean).float()
                img = self.scheduler.step(img_mean, t, img, noise).prev_sample
            else:
                img = img_mean
        
        return None, img.float()

class LDM4TS(nn.Module):
    def __init__(self, args):
        super(LDM4TS, self).__init__()
        self.args = args
        self.device = args.device
        self.seq_len = args.seq_len
        self.pred_len = args.pred_len
        self.label_len = getattr(args, 'label_len', args.pred_len // 2)
        self.input_size = args.num_vars
        
        args.image_size = getattr(args, 'image_size', 64)
        args.periodicity = getattr(args, 'periodicity', max(4, self.seq_len // 16))
        args.latent_dim = getattr(args, 'latent_dim', 256)
        args.freq_dim = getattr(args, 'freq_dim', self.input_size * self.seq_len + 2)
        args.timesteps = getattr(args, 'timesteps', 20)
        args.beta_start = getattr(args, 'beta_start', 0.0001)
        args.beta_end = getattr(args, 'beta_end', 0.02)
        args.noise_scale = getattr(args, 'noise_scale', 0.3)
        
        self.vision_encoder = MT2VEncoder(args)
        self.fft_transformer = FFTTransformer()
        self.diffusion_model = DiffusionModel(args)
        
        self.output_head = nn.Sequential(
            nn.Linear(3 * args.image_size * args.image_size, 1024),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.2),
            nn.Linear(1024, 512),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.2),
            nn.Linear(512, self.pred_len * self.input_size)
        )
        
    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, sample_times=5):
        B, L, D = x_enc.shape
        device = x_enc.device
        
        x_enc = x_enc.float()
        if x_mark_enc is not None:
            x_mark_enc = x_mark_enc.float()
        if x_dec is not None:
            x_dec = x_dec.float()
        if x_mark_dec is not None:
            x_mark_dec = x_mark_dec.float()
        
        # Generate image representations
        images_seg = self.vision_encoder(x_enc, method='seg')
        images_gaf = self.vision_encoder(x_enc, method='gaf')
        images_rp = self.vision_encoder(x_enc, method='rp')
        
        image_output = torch.cat([images_seg, images_gaf, images_rp], dim=1)
        
        # Generate frequency embedding
        freq_embedding = self.fft_transformer(x_enc.view(B, -1))
        
        # Derive the sampling seed from --seed so that different runs draw different
        # trajectories. Previously hard-coded to 42, which made the sample spread
        # independent of --seed (audit A10).
        base_seed = getattr(self.args, 'seed', 42)
        torch.manual_seed(base_seed)
        
        try:
            # Get base prediction
            with torch.no_grad():
                _, base_image = self.diffusion_model.sample(
                    image_output.shape, 
                    x_cond=None, 
                    freq_cond=freq_embedding
                )
                
                flattened = base_image.view(B, -1)
                base_output = self.output_head(flattened)
                base_output = base_output.reshape(B, self.pred_len, self.input_size)
            
            # Generate multiple samples
            all_samples = [base_output]
            sample_count = min(sample_times, 100)
            
            for i in range(1, sample_count):
                torch.manual_seed(base_seed + i * 17)
                
                with torch.no_grad():
                    _, sample_image = self.diffusion_model.sample(
                        image_output.shape,
                        x_cond=None,
                        freq_cond=freq_embedding
                    )
                    
                    flattened = sample_image.view(B, -1)
                    output = self.output_head(flattened)
                    output = output.reshape(B, self.pred_len, self.input_size)
                    
                    noise_scale = 0.01 * (i / sample_count)
                    noise = torch.randn_like(output) * noise_scale
                    output = output + noise
                    
                    all_samples.append(output)
            
            # Stack samples [S, B, pred_len, D] -> [B, S, pred_len, D]
            all_samples = torch.stack(all_samples, dim=0)
            samples_T = all_samples.permute(1, 0, 2, 3)
            
            # Sort samples for each position
            sorted_samples = torch.zeros_like(samples_T)
            for b in range(B):
                for t in range(self.pred_len):
                    for d in range(self.input_size):
                        point_samples = samples_T[b, :, t, d]
                        sorted_samples[b, :, t, d], _ = torch.sort(point_samples)
            
            return sorted_samples
            
        except Exception as e:
            # Fallback to simple prediction
            flattened = image_output.view(B, -1)
            base_pred = self.output_head(flattened).reshape(B, self.pred_len, self.input_size)
            
            samples = []
            for i in range(sample_times):
                noise_scale = 0.01 * (i + 1)
                sample = base_pred + torch.randn_like(base_pred) * noise_scale
                samples.append(sample)
            
            stacked_samples = torch.stack(samples, dim=1)
            sorted_samples = torch.zeros_like(stacked_samples)
            for b in range(B):
                for t in range(self.pred_len):
                    for d in range(self.input_size):
                        sorted_samples[b, :, t, d], _ = torch.sort(stacked_samples[b, :, t, d])
            
            return sorted_samples
    
    def train_forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        B, L, D = x_enc.shape
        device = x_enc.device
        
        x_enc = x_enc.float()
        if x_mark_enc is not None:
            x_mark_enc = x_mark_enc.float()
        x_dec = x_dec.float()
        if x_mark_dec is not None:
            x_mark_dec = x_mark_dec.float()
        
        # Get image representations
        images_seg = self.vision_encoder(x_enc, method='seg')
        images_gaf = self.vision_encoder(x_enc, method='gaf')
        images_rp = self.vision_encoder(x_enc, method='rp')
        
        image_output = torch.cat([images_seg, images_gaf, images_rp], dim=1)
        
        # Get frequency features
        freq_embedding = self.fft_transformer(x_enc.view(B, -1))
        
        # Get target values
        target = x_dec[:, -self.pred_len:, :]
        
        # Random timestep
        t = torch.randint(0, self.diffusion_model.timesteps, (B,), device=device)
        
        # Add noise
        noisy_image, noise = self.diffusion_model.forward_diffusion(image_output, t)
        
        # Predict
        predicted_image, _ = self.diffusion_model.reverse_diffusion(noisy_image, t, None, freq_embedding)
        
        # Calculate diffusion loss
        diffusion_loss = F.mse_loss(predicted_image, image_output)
        
        # Output prediction
        flattened = predicted_image.view(B, -1)
        output = self.output_head(flattened)
        output = output.reshape(B, self.pred_len, self.input_size)
        
        # Calculate prediction loss
        mse_loss = F.mse_loss(output, target)
        
        # Combined loss
        loss = mse_loss + 0.5 * diffusion_loss
        
        return loss 
    
    def get_optimizer_compatible_parameters(self):
        """
        Get parameters that are compatible with standard optimizers.
        This helps avoid potential parameter mismatch issues.
        """
        params = []
        for name, param in self.named_parameters():
            if param.requires_grad:
                params.append(param)
        return params 