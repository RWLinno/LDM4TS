'''
Version: 1.30
Framework Description:
This framework transforms raw time series data into multiple image representations (including SEG, GAF, and RP). 
After masking, the images are fed into an encoder to map the data into a latent space. 
In the latent space, frequency domain information and descriptive text are used as conditional controls. 
The data undergoes a diffusion process and denoising through a U-Net. 
Finally, the reconstruction embeddings with temporal projection are fused to generate the final time series, achieving an end-to-end time series understanding and generation system.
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
        x_min = x.min()
        x_max = x.max()
        if x_max - x_min < eps:
            return torch.zeros_like(x)
        return (x - x_min) / (x_max - x_min + eps)

    def segmentation(self, x):
        B, L, D = x.shape
        x = einops.rearrange(x, 'b s d -> b d s')  # [B, D, L]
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
        
        x_channels = []
        for i in range(D):
            channel = x_resize[:, i:i+1]  # [B, 1, H, W]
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
                gaf[b, d] = self.normalize_minmax(cos_sum)  # Ensure within [0,1]
        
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
        x = x - x.min()
        x = x / (x.max() + 1e-6)
        return x

    @torch.no_grad()
    def save_images(self, images, method, batch_idx):
        save_dir = "image_visualization"
        os.makedirs(save_dir, exist_ok=True)
        
        for i, img_tensor in enumerate(images):
            img_tensor = img_tensor.cpu().numpy()
            if img_tensor.shape[0] == 1:  # Grayscale
                img_tensor = img_tensor[0]
            else:  # RGB
                img_tensor = img_tensor.transpose(1, 2, 0)
            img_tensor = (img_tensor * 255).clip(0, 255).astype(np.uint8)
            if len(img_tensor.shape) == 2:  # Grayscale
                img = Image.fromarray(img_tensor, mode='L')
            else:  # RGB
                img = Image.fromarray(img_tensor, mode='RGB')
            img.save(os.path.join(save_dir, f"image_{method}_{batch_idx}_{i}.png"))

    def stft_spectrogram(self, x):
        """
        Convert time series to images using Short-Time Fourier Transform (STFT).
        
        Args:
            x: Input tensor [B, L, D]
            
        Returns:
            Tensor [B, 1, image_size, image_size]
        """
        B, L, D = x.shape
        
        # Parameters for STFT
        n_fft = min(128, L)  # Number of FFT points
        hop_length = max(1, n_fft // 4)  # Hop length between windows
        win_length = n_fft  # Window length
        
        # Initialize output tensor
        spectrograms = torch.zeros(B, D, n_fft//2+1, (L-1)//hop_length+1, device=x.device)
        
        # Calculate STFT for each sample and dimension
        for b in range(B):
            for d in range(D):
                # Normalize the time series
                ts = self.normalize_minmax(x[b, :, d])
                
                # Apply STFT
                stft_result = torch.stft(
                    ts, 
                    n_fft=n_fft,
                    hop_length=hop_length,
                    win_length=win_length,
                    window=torch.hann_window(win_length, device=x.device),
                    return_complex=True
                )
                
                # Calculate magnitude spectrum (log scale for better visualization)
                magnitude = torch.log1p(torch.abs(stft_result))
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
        """
        Convert time series to images using Wavelet Transform.
        This is a simplified implementation - for production use, 
        consider using PyWavelets library.
        
        Args:
            x: Input tensor [B, L, D]
            
        Returns:
            Tensor [B, 1, image_size, image_size]
        """
        B, L, D = x.shape
        
        # Initialize output tensor (use power of 2 for levels)
        max_level = min(6, int(np.log2(L)))  # Maximum decomposition level
        coeffs_size = 2**max_level  # Target size for coefficients
        scalograms = torch.zeros(B, D, coeffs_size, coeffs_size, device=x.device)
        
        # For each batch and dimension
        for b in range(B):
            for d in range(D):
                # Normalize the time series
                ts = self.normalize_minmax(x[b, :, d])
                
                # Pad to power of 2 if needed
                pad_len = 0
                if L < 2**max_level:
                    pad_len = 2**max_level - L
                    ts = F.pad(ts, (0, pad_len), mode='constant', value=0)
                
                # Create a matrix to store coefficients at different scales
                coeffs = torch.zeros(coeffs_size, coeffs_size, device=x.device)
                
                # Perform multi-level discrete wavelet transform (simplified version)
                current_len = len(ts)
                row_idx = 0
                
                for level in range(max_level):
                    # Simple approximation of wavelet decomposition
                    # Low-pass filter (average of adjacent values)
                    lp = 0.5 * (ts[0::2] + ts[1::2])
                    # High-pass filter (difference of adjacent values)
                    hp = 0.5 * (ts[0::2] - ts[1::2])
                    
                    # Place coefficients in the matrix
                    next_len = current_len // 2
                    coeffs[row_idx, :next_len] = hp
                    row_idx += 1
                    
                    # Continue with low-pass coefficients
                    ts = lp
                    current_len = next_len
                
                # Last approximation coefficients
                coeffs[row_idx, :current_len] = ts
                
                # Apply log scaling for better visualization
                coeffs = torch.log1p(torch.abs(coeffs))
                scalograms[b, d] = self.normalize_minmax(coeffs)
        
        # Average across dimensions
        scalograms = scalograms.mean(dim=1, keepdim=True)
        
        # Resize to target dimensions
        scalograms = F.interpolate(
            scalograms, 
            size=(self.image_size, self.image_size),
            mode='bilinear',
            align_corners=False
        )
        
        return scalograms

    def forward(self, x, method='seg', save_images=False):
        """
        Args:
            x: Input tensor [B, L, D] (e.g., [32, 96, 7])
            method: 'seg', 'gaf', 'rp', 'stft', or 'wavelet'
            save_images: Whether to save visualization
        Returns:
            Tensor [B, C, image_size, image_size] where C=1
        """
        B, L, D = x.shape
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
        else:
            raise ValueError(f"Unknown method: {method}. Choose from 'seg', 'gaf', 'rp', 'stft', or 'wavelet'")
        
        output = self.norm(output)

        if save_images:
            self.save_images(output, method, B)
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

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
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
            images_seg = self.vision_encoder(x_enc_t, method='seg', save_images=self.config.save_images)
            images_gaf = self.vision_encoder(x_enc_t, method='gaf', save_images=self.config.save_images)
            images_rp = self.vision_encoder(x_enc_t, method='rp', save_images=self.config.save_images)
            #images_stft = self.vision_encoder(x_enc_t, method='stft', save_images=self.config.save_images)
            #images_wavelet = self.vision_encoder(x_enc_t, method='wavelet', save_images=self.config.save_images)

        if self.output_type == "without_seg":
            images_seg = torch.zeros_like(images_seg)
        if self.output_type == "without_gaf":
            images_gaf = torch.zeros_like(images_gaf)
        if self.output_type == "without_rp":
            images_rp = torch.zeros_like(images_rp)

        # Overlap the channels of images and transform the image to latent space
        # [B, 3, img_size, img_size]        
        image_output = torch.cat([images_seg, images_gaf, images_rp], dim=1)  # [32, 27, 64, 64]
        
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

        # temporal projection
        temporal_features, attns = self.temporal_encoder(patches)  # [BxD=224, channels=12, d_dim=256]
        temporal_features = temporal_features.view(-1, n_vars, temporal_features.size(-2), temporal_features.size(-1))  # [32, 7, 12, 256]
        temporal_features = temporal_features.permute(0, 1, 3, 2)  # [32, 7, 256, 12]
        temporal_output = self.temporal_head(temporal_features).permute(0, 2, 1)  # [32, 7, 96] => [B=32, pred_len=96, out_dim=7]
            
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