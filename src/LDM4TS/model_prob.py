"""
LDM4TS: Multi-View Vision Transformation and Multi-Modal 
Conditional-Guided Latent Diffusion for Time Series Forecasting

This module implements a latent diffusion model for time series forecasting with:
1. Multi-view vision transformation for time series to image conversion
2. Multi-modal conditional-guided latent diffusion model using pre-trained stable diffusion
3. Temporal projection and multi-modal fusion for final predictions
"""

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
from .VE import *
from .FC import *
from .Embed import *
from transformers import BertModel, BertTokenizer
from diffusers import StableDiffusionPipeline, AutoencoderKL, UNet2DConditionModel
from diffusers import DDPMScheduler, DDIMScheduler, DPMSolverMultistepScheduler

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
        
        # Generate initial latent noise
        base_noise = torch.randn(latent_shape, device=device)
        
        batch_size, channels, height, width = latent_shape
        
        time_mask = torch.linspace(0.8, 1.2, height, device=device).view(1, 1, height, 1).repeat(batch_size, 1, 1, width)
        extra_noise = torch.randn(batch_size, channels, 1, width, device=device).repeat(1, 1, height, 1) * 0.3
        
        latents = base_noise * time_mask + extra_noise
        
        noise_history = [latents.clone()]
        
        # Denoise latents
        for i, t in enumerate(self.scheduler.timesteps):
            # Expand timesteps for batch dimension
            timestep = t.expand(latent_shape[0])
            
            if i > 0 and i % 5 == 0:
                noise_scale = 0.05 * (1.0 - i / len(self.scheduler.timesteps))
                conditioning = conditioning + torch.randn_like(conditioning) * noise_scale
            
            # Predict noise
            noise_pred = self.unet(latents, timestep, encoder_hidden_states=conditioning).sample
            
            if i > 0 and i < len(self.scheduler.timesteps) - 5:
                prev_noise = noise_history[-1]
                history_weight = 0.1 * (1.0 - i / len(self.scheduler.timesteps))
                noise_pred = noise_pred * (1 - history_weight) + prev_noise * history_weight
            
            # Scheduler step
            scheduler_output = self.scheduler.step(noise_pred, t, latents)
            latents = scheduler_output.prev_sample
            
            if i % 3 == 0 and i < len(self.scheduler.timesteps) - 5:
                noise_history.append(noise_pred.clone())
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
        # Ensure probabilistic forecasting is enabled
        if not hasattr(self, 'prob_forecasting'):
            self.prob_forecasting = True
            
        if not hasattr(self, 'num_samples'):
            self.num_samples = 100
            
        if not hasattr(self, 'uncertainty_method'):
            self.uncertainty_method = 'diffusion'
            
        if not hasattr(self, 'pred_noise_level'):
            self.pred_noise_level = 0.05
            
        print(f"Predicting with {self.uncertainty_method} method, {self.num_samples} samples")
        
        # Use probabilistic_forecast to generate samples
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
        
        # Extract trend and seasonality information from historical time series
        def extract_trends(x, pred_len):
            """Extract simple linear trends and seasonality"""
            # Extract last time window as reference
            last_window = x[:, -min(48, x.shape[1]):, :]
            
            # Calculate simple linear trend (last segment data)
            if last_window.shape[1] >= 3:
                slopes = (last_window[:, -1] - last_window[:, 0]) / (last_window.shape[1] - 1)
                slopes = slopes.unsqueeze(1)  # [B, 1, D]
            else:
                slopes = torch.zeros((x.shape[0], 1, x.shape[2]), device=x.device)
            
            # Create trend prediction
            trend = torch.stack([slopes * t for t in range(pred_len)], dim=1)  # [B, pred_len, D]
            
            # Extract simple periodicity (if data is long enough)
            if x.shape[1] >= 24:
                # Try to detect daily periodicity (assuming data granularity is less than a day)
                day_pattern = None
                for period in [24, 12, 8, 6]:
                    if x.shape[1] >= 2 * period:
                        # Take average of last two cycles
                        p1 = x[:, -2*period:-period, :]
                        p2 = x[:, -period:, :]
                        pattern = (p1 + p2) / 2
                        # Calculate difference between cycle start and end to judge if periodicity exists
                        if torch.norm(pattern[:, 0, :] - pattern[:, -1, :]) < torch.norm(pattern[:, 0, :] - pattern[:, period//2, :]):
                            day_pattern = pattern
                            break
                
                if day_pattern is not None:
                    # Generate seasonal prediction based on detected cycle
                    seasonality = torch.cat([day_pattern] * (pred_len // day_pattern.shape[1] + 1), dim=1)
                    seasonality = seasonality[:, :pred_len, :]
                    return trend, seasonality
                
            # If no significant cycle detected, return zero seasonality
            seasonality = torch.zeros((x.shape[0], pred_len, x.shape[2]), device=x.device)
            return trend, seasonality
        
        # 1. Get baseline point prediction
        baseline_pred = self.forward(x_enc, x_mark_enc, x_dec, x_mark_dec, mask)
        
        # Analyze seasonality and temporal patterns in historical data
        x_flat = x_enc.reshape(B, -1)
        fft_features = torch.abs(torch.fft.rfft(x_flat, dim=1))
        # Get indices of main frequencies (excluding DC component)
        _, top_freqs = torch.topk(fft_features[:, 1:], k=min(5, fft_features.shape[1]-1), dim=1)
        top_freqs = top_freqs + 1  # Adjust indices (skipped DC component)
        
        # Pre-allocate memory
        samples = torch.zeros((B, self.pred_len, self.out_dim, num_samples), device=x_enc.device)
        
        # 2. Generate samples based on uncertainty estimation method
        if self.uncertainty_method == 'diffusion':
            # --- Diffusion model-based sampling ---
            
            # Normalize input (shared across all samples)
            x_enc_norm, means, stdev = Normalization(x_enc)
            x_enc_t = x_enc_norm.permute(0, 2, 1)
            
            # Create patches and multi-view images (deterministic components)
            patches, n_vars = self.patch_embedding(x_enc_t)
            images_seg = self.vision_encoder(x_enc_t, method='seg', save_images=False)
            images_gaf = self.vision_encoder(x_enc_t, method='gaf', save_images=False)
            images_rp = self.vision_encoder(x_enc_t, method='rp', save_images=False)
            image_output = torch.cat([images_seg, images_gaf, images_rp], dim=1)
            
            # Generate conditions (deterministic components)
            freq_embedding = self.fft_transformer(x_enc_norm.view(B, -1))
            prompt = generate_description(x_enc, self.config.description, self.pred_len, self.seq_len)
            
            # Prepare diffusion model conditioning embeddings
            tokenized = self.diffusion_encoder.tokenizer(
                prompt, return_tensors="pt", padding=True, truncation=True
            ).to(x_enc.device)
            text_embeddings = torch.mean(self.diffusion_encoder.text_encoder(**tokenized).last_hidden_state, dim=1)
            text_embeddings = self.diffusion_encoder.text_projection(text_embeddings)
            freq_embeddings = self.diffusion_encoder.freq_embedding_projection(freq_embedding)
            
            # Combine conditions
            combined_embeddings = torch.cat([text_embeddings, freq_embeddings], dim=1)
            conditioning = self.diffusion_encoder.fusion_layer(combined_embeddings).unsqueeze(1)
            
            # Process temporal features (deterministic part)
            temporal_features, _ = self.temporal_encoder(patches)
            temporal_features = temporal_features.view(B, D, temporal_features.size(-2), temporal_features.size(-1))
            temporal_features = temporal_features.permute(0, 1, 3, 2)
            temporal_output = self.temporal_head(temporal_features).permute(0, 2, 1)
                
            # Extract trend and seasonal components
            trend, seasonality = extract_trends(x_enc, self.pred_len)
            
            # Get latent variable shape
            with torch.no_grad():
                latent_dist = self.diffusion_encoder.autoencoder.encode(image_output).latent_dist
                latent = latent_dist.sample()
                latent = latent * 0.18215
                latent_shape = latent.shape
                
            # For each sample
            for s in range(num_samples):
                # Generate different noise and diffusion strategies for each sample
                
                # Initialize noise with more randomness
                noise_scale = 1.0 + 0.2 * torch.randn(1, device=x_enc.device).item()  # Random noise coefficient
                
                # Create more complex initial noise with temporal gradients
                base_noise = torch.randn(latent_shape, device=x_enc.device)
                time_gradient = torch.linspace(0.8, 1.2, latent_shape[2], device=x_enc.device)
                time_gradient = time_gradient.view(1, 1, -1, 1).repeat(latent_shape[0], latent_shape[1], 1, latent_shape[3])
                latents = base_noise * time_gradient * noise_scale
                
                # More complex timestep settings
                num_timesteps = getattr(self.config, 'num_timesteps', 300)
                self.diffusion_encoder.scheduler.set_timesteps(num_timesteps, device=x_enc.device)
                timesteps = self.diffusion_encoder.scheduler.timesteps
                
                # Introduce more randomness, use different timestep sequences for different samples
                if s > 0:
                    step_skip = s % 3  # Each sample uses different step sets
                    curr_timesteps = timesteps[step_skip::3]  # Speed up computation for different samples
                else:
                    curr_timesteps = timesteps  # First sample uses full timesteps
                
                # Temporal variation of conditions
                current_cond = conditioning.clone()
                
                # Add trend and seasonal adjustments for diffusion
                trend_factor = 0.1 + 0.2 * (s / num_samples)  # Different samples have different trend weights
                
                # Add time-related bias to conditions
                if s > 0 and trend.shape[0] == B:
                    trend_embed = trend.reshape(B, -1).float()  # [B, pred_len*D]
                    if trend_embed.shape[1] > current_cond.shape[-1]:
                        trend_embed = trend_embed[:, :current_cond.shape[-1]]
                    else:
                        trend_embed = F.pad(trend_embed, (0, current_cond.shape[-1] - trend_embed.shape[1]))
                    
                    trend_embed = trend_embed.unsqueeze(1)  # [B, 1, embed_dim]
                    current_cond = current_cond + trend_embed * trend_factor
                
                # Denoise latent variables
                for t in curr_timesteps:
                    # Expand timesteps for batch dimension
                    timestep = t.expand(latent_shape[0])
                    
                    # Add random perturbation to conditions
                    current_step_cond = current_cond
                    if s > 0:
                        noise_level = 0.02 * (1.0 - timestep.float() / num_timesteps)
                        current_step_cond = current_step_cond + torch.randn_like(current_step_cond) * noise_level
                    
                    # Predict noise
                    noise_pred = self.diffusion_encoder.unet(
                        latents, timestep, encoder_hidden_states=current_step_cond
                    ).sample
                    
                    # Scheduler step
                    scheduler_output = self.diffusion_encoder.scheduler.step(noise_pred, t, latents)
                    latents = scheduler_output.prev_sample
                
                # Decode latent variables to images
                with torch.no_grad():
                    sampled_image = self.diffusion_encoder.autoencoder.decode(latents / 0.18215).sample
                
                # Process visual output
                visual_output_flat = self.output_head(sampled_image)
                visual_output = visual_output_flat.view(B, self.pred_len, self.out_dim)  # [B, pred_len, out_dim]
                
                # Combine temporal and visual outputs
                gate_input = torch.cat([temporal_output, visual_output], dim=-1)
                gate_weights = self.gate(gate_input)
                output = gate_weights[:, :, 0:1] * temporal_output + gate_weights[:, :, 1:2] * visual_output
                
                # Adjust based on historical trends
                if s > 0:
                    # Add detectable trend and seasonal influences to some samples
                    trend_weight = 0.5 * torch.rand(1, device=x_enc.device).item()
                    seasonal_weight = 0.3 * torch.rand(1, device=x_enc.device).item()
                    output = output + trend * trend_weight + seasonality * seasonal_weight
                
                # Denormalize
                output = output * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
                output = output + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
                
                # Add randomness to increase diversity
                if s > 0:  # Keep first sample's clean prediction
                    # Adjust noise coefficient based on prediction size and sample index
                    # Higher index means more noise
                    noise_factor = self.pred_noise_level * (0.5 + s / num_samples)
                    
                    # Time-related noise
                    time_varying_noise = torch.randn(B, self.pred_len, 1, device=x_enc.device)
                    time_varying_noise = torch.cat([time_varying_noise[:, 0:1, :], 
                                                  time_varying_noise[:, :-1, :] + torch.randn_like(time_varying_noise[:, :-1, :]) * 0.5], 
                                                  dim=1)  # Random walk noise
                    
                    # Apply time-varying noise
                    noise = time_varying_noise * torch.randn_like(output) * noise_factor * torch.abs(output) + 1e-6
                    output = output + noise
                    
                    # Ensure initial point is consistent with history (reduce discontinuous jumps)
                    first_step_adjust = 0.5 * (1.0 - s / num_samples)
                    output[:, 0, :] = output[:, 0, :] * (1 - first_step_adjust) + x_enc[:, -1, :] * first_step_adjust
                
                # Store sample
                samples[:, :, :, s] = output
                
        elif self.uncertainty_method == 'dropout':
            # --- Monte Carlo Dropout-based sampling ---
            
            def enable_dropout(model):
                for module in model.modules():
                    if isinstance(module, nn.Dropout):
                        module.train()
            
            enable_dropout(self)
            
            # Extract trends and seasonality
            trend, seasonality = extract_trends(x_enc, self.pred_len)
            
            for s in range(num_samples):
                # Forward pass with dropout enabled
                output = self.forward(x_enc, x_mark_enc, x_dec, x_mark_dec, mask)
                
                # Add trend and seasonal effects
                if s > 0:
                    trend_weight = 0.2 * torch.rand(1, device=x_enc.device).item() * (s / num_samples)
                    seasonal_weight = 0.1 * torch.rand(1, device=x_enc.device).item() * (s / num_samples)
                    output = output + trend * trend_weight + seasonality * seasonal_weight
                
                # Add randomness to increase inter-sample diversity
                if s > 0:  # Keep first sample's clean prediction
                    # Time-related noise
                    time_varying_factor = torch.zeros(B, self.pred_len, 1, device=x_enc.device)
                    for t in range(1, self.pred_len):
                        time_varying_factor[:, t, :] = time_varying_factor[:, t-1, :] + 0.02 * torch.randn_like(time_varying_factor[:, t-1, :])
                    
                    # Apply time-varying noise
                    noise_factor = self.pred_noise_level * (0.5 + 0.5 * s / num_samples)
                    noise = time_varying_factor * torch.randn_like(output) * noise_factor * torch.abs(output) + 1e-6
                    output = output + noise
                    
                    # Ensure initial point is continuous with history
                    output[:, 0, :] = output[:, 0, :] * 0.8 + x_enc[:, -1, :] * 0.2
                
                samples[:, :, :, s] = output
                
        elif self.uncertainty_method == 'ensemble':
            # --- Enhanced ensemble method with better diversity ---
            
            # Extract trends and seasonality
            trend, seasonality = extract_trends(x_enc, self.pred_len)
            
            for s in range(num_samples):
                if s == 0:
                    # First sample is baseline prediction
                    output = baseline_pred.clone()
                else:
                    # Create "virtual ensemble members" by perturbing inputs and model behavior
                    
                    # 1. Slightly perturb input (simulate different ensemble model views)
                    perturbation_scale = 0.02 + 0.03 * (s / num_samples)
                    
                    # Add time-related input perturbation
                    time_pattern = torch.zeros(B, L, 1, device=x_enc.device)
                    for t in range(1, L):
                        # Use random walk to create time patterns
                        time_pattern[:, t, :] = time_pattern[:, t-1, :] + 0.05 * torch.randn_like(time_pattern[:, t-1, :])
                    
                    # Apply time-related perturbation
                    input_noise = time_pattern * torch.randn_like(x_enc) * perturbation_scale * torch.abs(x_enc) + 1e-6
                    perturbed_input = x_enc + input_noise
                    
                    # 2. Generate prediction using perturbed input
                    output = self.forward(perturbed_input, x_mark_enc, x_dec, x_mark_dec, mask)
                    
                    # 3. Add trend and seasonal effects
                    trend_weight = 0.3 * torch.rand(1, device=x_enc.device).item() * (s / num_samples)
                    seasonal_weight = 0.2 * torch.rand(1, device=x_enc.device).item() * (s / num_samples)
                    output = output + trend * trend_weight + seasonality * seasonal_weight
                    
                    # 4. Add prediction proportional noise representing model parameter differences
                    noise_scale = 0.02 + 0.06 * (s / num_samples)  # Scale by sample index
                    
                    # Time-related noise patterns
                    time_pattern = torch.zeros(B, self.pred_len, 1, device=x_enc.device)
                    for t in range(1, self.pred_len):
                        time_pattern[:, t, :] = time_pattern[:, t-1, :] + 0.1 * torch.randn_like(time_pattern[:, t-1, :])
                    
                    pred_noise = time_pattern * torch.randn_like(output) * noise_scale * torch.abs(output) + 1e-6
                    output = output + pred_noise
                    
                    # Ensure initial point is continuous with history
                    output[:, 0, :] = output[:, 0, :] * 0.7 + x_enc[:, -1, :] * 0.3
                
                samples[:, :, :, s] = output
        
        # Ensure point prediction is median of samples for better robustness
        # This makes point prediction more consistent with probabilistic view
        if num_samples >= 5:  # Only when there are enough samples for meaningful statistics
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

class OutputHead(nn.Module):
    def __init__(self, config):
        super(OutputHead, self).__init__()
        self.pred_len = config.pred_len
        self.out_dim = config.c_out
        self.image_size = config.image_size
        
        # Use hierarchical convolutional network to process temporal information
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.act1 = nn.GELU()
        
        # Add second convolutional layer to increase feature extraction capability
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.act2 = nn.GELU()
        
        # Add third convolutional layer while maintaining time series information
        self.conv3 = nn.Conv2d(32, self.pred_len, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(self.pred_len)
        self.act3 = nn.GELU()
        
        # Add self-attention mechanism to capture dependencies between time steps
        self.time_attn = nn.MultiheadAttention(
            embed_dim=self.image_size*self.image_size,
            num_heads=4,
            batch_first=True
        )
        
        # Project to output dimensions
        self.fc = nn.Sequential(
            nn.Linear(self.image_size * self.image_size, self.image_size),
            nn.GELU(),
            nn.Linear(self.image_size, self.out_dim)
        )
        
        # Ensure different time steps have different biases
        self.time_bias = nn.Parameter(torch.randn(self.pred_len, 1, self.out_dim) * 0.02)

    def forward(self, x):
        batch_size, channels, height, width = x.size()
        
        # Enhanced feature extraction
        x = self.act1(self.bn1(self.conv1(x)))  # [B, 16, H, W]
        x = self.act2(self.bn2(self.conv2(x)))  # [B, 32, H, W]
        x = self.act3(self.bn3(self.conv3(x)))  # [B, pred_len, H, W]
        
        # Treat each prediction step as a feature map
        x = x.view(batch_size, self.pred_len, height * width)  # [B, pred_len, H*W]
        
        # Apply self-attention to allow time steps to influence each other
        attn_output, _ = self.time_attn(x, x, x)  # [B, pred_len, H*W]
        
        # Add residual connection
        x = x + attn_output
        
        # Project to output dimensions
        x = self.fc(x)  # [B, pred_len, out_dim]
        
        # Add time bias to ensure each time step has different baseline predictions
        x = x + self.time_bias
        
        return x
    
