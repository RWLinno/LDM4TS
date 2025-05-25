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
        self.d_ldm = config.d_ldm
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
            nn.ReLU()
        )
        
        self.text_projection = nn.Sequential(
            nn.Linear(self.d_ff, self.d_ldm),
            nn.LayerNorm(self.d_ldm),
            nn.ReLU()
        )
        
        self.fusion_layer = nn.Sequential(
            nn.Linear(self.d_ldm * 2, self.d_ldm),
            nn.LayerNorm(self.d_ldm),
            nn.ReLU()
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
            # images_stft = self.vision_encoder(x_enc_t, method='stft', save_images=self.config.save_images)
            # images_wavelet = self.vision_encoder(x_enc_t, method='wavelet', save_images=self.config.save_images)
            # images_mel = self.vision_encoder(x_enc_t, method='mel', save_images=self.config.save_images)
            # images_mtf = self.vision_encoder(x_enc_t, method='mtf', save_images=self.config.save_images)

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
        self.inference_steps = 20  # Reduce inference steps
        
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

class OutputHead(nn.Module):
    def __init__(self, config):
        super(OutputHead, self).__init__()
        self.pred_len = config.pred_len
        self.out_dim = config.c_out
        self.conv1 = nn.Conv2d(3, config.pred_len, kernel_size=3, padding=1)
        self.conv2 = nn.Linear(config.image_size * config.image_size, self.out_dim)
        self.bn = nn.BatchNorm2d(self.pred_len)
        self.relu = nn.LeakyReLU(0.1)

    def forward(self, x):
        batch_size, channels, height, width = x.size()
        x = self.conv1(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.conv2(x.view(batch_size, self.pred_len, -1))
        x = self.relu(x)
        return x