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
import warnings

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

class MMCGUNet(nn.Module):
    def __init__(self, config):
        super(MMCGUNet, self).__init__()
        self.config = config
        self.d_ff = config.d_ff
        self.d_ldm = config.d_ldm
        self.unet_layers = config.unet_layers
        self.image_size = config.image_size
        self.use_ddim = getattr(config, 'use_ddim', False)
        # P0.3 VAE control (R1.2/R5.1/R7.5): vae_mode in
        #   'frozen'   : pretrained SD-VAE, frozen (default / paper).
        #   'trainable': pretrained SD-VAE, fine-tuned end-to-end.
        #   'ts_ae'    : lightweight time-series conv autoencoder, trained.
        #   'direct'   : no VAE; project image directly to latent (bypass encode/decode).
        self.vae_mode = getattr(config, 'vae_mode', 'frozen')
        if self.vae_mode in ('frozen', 'trainable'):
            self.autoencoder = AutoencoderKL.from_pretrained(
                "CompVis/stable-diffusion-v1-4", subfolder="vae", torch_dtype=torch.float16
            )
        elif self.vae_mode == 'ts_ae':
            self.autoencoder = self._create_autoencoder()
        else:  # 'direct'
            self.autoencoder = self._create_autoencoder()  # used only as latent shaper

        self.text_encoder = None
        self.tokenizer = None
        try:
            self.text_encoder = BertModel.from_pretrained("bert-base-uncased")
            self.tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
        except (RuntimeError, torch.cuda.OutOfMemoryError) as e:
            warnings.warn(f"BERT initialization failed due to OOM: {e}. Text encoder set to None.")
            torch.cuda.empty_cache()

        if config.freeze_ldm:
            # Freeze the autoencoder ONLY in 'frozen' mode; 'trainable'/'ts_ae' train it.
            if self.vae_mode == 'frozen':
                for param in self.autoencoder.parameters():
                    param.requires_grad = False
            if self.text_encoder is not None:
                for param in self.text_encoder.parameters():
                    param.requires_grad = False

        self.unet = UNet2DConditionModel(
            sample_size=self.image_size,
            in_channels=4,
            out_channels=4,
            layers_per_block=self.unet_layers,
            block_out_channels=(8, 24, 32),
            down_block_types=("DownBlock2D", "AttnDownBlock2D", "AttnDownBlock2D"),
            up_block_types=("AttnUpBlock2D", "AttnUpBlock2D", "UpBlock2D"),
            attention_head_dim=4,
            use_linear_projection=True,
            cross_attention_dim=self.d_ldm,
            norm_num_groups=8
        )
        self.freq_embedding_projection = nn.Sequential(
            nn.Linear(config.freq_embedding_dim, self.d_ldm),
            nn.LayerNorm(self.d_ldm),
            nn.GELU(),
            nn.Dropout(0.1)
        )
        if self.text_encoder is not None:
            self.text_projection = nn.Sequential(
                nn.Linear(self.d_ff, self.d_ldm),
                nn.LayerNorm(self.d_ldm),
                nn.GELU(),
                nn.Dropout(0.1)
            )
        else:
            self.text_projection = None
        # P0.4 numeric-MLP TC control (R7.7): projects numeric statistics directly, no BERT.
        # enc_in*4 (min/max/med/trend) + 5 (top-k lags). Lazily sized on first use.
        self.numeric_projection = None
        self.fusion_layer = nn.Sequential(
            nn.Linear(self.d_ldm * 2, self.d_ldm * 2),
            nn.LayerNorm(self.d_ldm * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(self.d_ldm * 2, self.d_ldm),
            nn.LayerNorm(self.d_ldm),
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
    
    def _create_autoencoder(self):
        class Autoencoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = nn.Sequential(
                    nn.Conv2d(3, 32, 4, 2, 1),
                    nn.ReLU(),
                    nn.Conv2d(32, 64, 4, 2, 1),
                    nn.ReLU(),
                    nn.Conv2d(64, 4, 3, 1, 1)
                )
                self.decoder = nn.Sequential(
                    nn.Conv2d(4, 64, 3, 1, 1),
                    nn.ReLU(),
                    nn.ConvTranspose2d(64, 32, 4, 2, 1),
                    nn.ReLU(),
                    nn.ConvTranspose2d(32, 3, 4, 2, 1),
                    nn.Sigmoid()
                )
            
            def encode(self, x):
                class LatentDist:
                    def __init__(self, latent):
                        self.latent = latent
                    def sample(self):
                        return self.latent
                return LatentDist(self.encoder(x))
            
            def decode(self, x):
                class Sample:
                    def __init__(self, sample):
                        self.sample = sample
                return Sample(self.decoder(x))
        
        return Autoencoder()

    def _initialize_buffers(self, device):
        if not hasattr(self, 'alphas') or self.alphas.device != device:
            self.scheduler.alphas_cumprod = self.scheduler.alphas_cumprod.to(device)
            timesteps = torch.arange(self.scheduler.num_train_timesteps, device=device)
            self.register_buffer('alphas', self.scheduler.alphas_cumprod[timesteps])
            self.register_buffer('alphas_prev', 
                torch.cat([self.scheduler.alphas_cumprod[:1], 
                          self.scheduler.alphas_cumprod[:-1]]))
            self.register_buffer('sqrt_one_minus_alphas', 
                torch.sqrt(1 - self.alphas))

    def forward(self, image_input, TC=None, FC=None, stochastic=False, TC_numeric=None):
        B = image_input.size(0)
        device = image_input.device
        
        if isinstance(self.scheduler, DDPMScheduler):
            if self.scheduler.alphas_cumprod.device != device:
                self.scheduler.alphas_cumprod = self.scheduler.alphas_cumprod.to(device)
            self._initialize_buffers(device)
        
        import contextlib
        # Gradient flows through the encoder only when the VAE is trainable/ts_ae.
        enc_ctx = torch.no_grad() if self.vae_mode == 'frozen' else contextlib.nullcontext()
        with enc_ctx:
            if self.vae_mode == 'direct':
                # Bypass VAE: use the ts-AE conv encoder as a plain (trainable) projector,
                # no SD scaling. Decoder side mirrors this (see below).
                latent = self.autoencoder.encoder(image_input)
            elif hasattr(self.autoencoder, 'encode') and self.vae_mode in ('frozen', 'trainable'):
                latent_dist = self.autoencoder.encode(image_input).latent_dist
                latent = latent_dist.sample()
                latent = latent * 0.18215
            else:  # ts_ae (lightweight conv AE: encode() returns a LatentDist with .sample())
                latent = self.autoencoder.encode(image_input).sample()
        if TC_numeric is not None:
            # P0.4 numeric-MLP control: project numeric statistics directly (no BERT).
            if self.numeric_projection is None:
                self.numeric_projection = nn.Sequential(
                    nn.Linear(TC_numeric.size(-1), self.d_ldm),
                    nn.LayerNorm(self.d_ldm), nn.GELU(), nn.Dropout(0.1),
                    nn.Linear(self.d_ldm, self.d_ldm), nn.LayerNorm(self.d_ldm), nn.GELU(),
                ).to(device)
            text_embeddings = self.numeric_projection(TC_numeric.to(device).float())
        elif TC is not None and self.text_encoder is not None and self.tokenizer is not None and self.text_projection is not None:
            try:
                with torch.no_grad():
                    tokenized = self.tokenizer(TC, return_tensors="pt", padding=True, truncation=True).to(device)
                    text_inputs = self.text_encoder(**tokenized).last_hidden_state
                    text_embeddings = torch.mean(text_inputs, dim=1)
                    if text_embeddings.size(-1) != self.d_ff:
                        if not hasattr(self, 'bert_adapter'):
                            self.bert_adapter = nn.Linear(text_embeddings.size(-1), self.d_ff).to(device)
                        text_embeddings = self.bert_adapter(text_embeddings)
                    text_embeddings = self.text_projection(text_embeddings)
            except Exception as e:
                warnings.warn(f"Text processing failed: {e}. Using zero embeddings.")
                text_embeddings = torch.zeros(B, self.d_ldm, device=device)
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
        if self.training:
            # Training: single random-timestep denoise step (matches Algorithm 1's
            # z_0 estimation). Fast, short gradient path; the U-Net is trained
            # end-to-end via the downstream forecasting MSE (D0.5).
            timesteps = torch.randint(
                low=0, high=self.scheduler.config.num_train_timesteps,
                size=(B,), device=device
            ).long()
            noise = torch.randn_like(latents)
            noisy_latents = self.scheduler.add_noise(latents, noise, timesteps)
            noise_pred = self.unet(noisy_latents, timesteps, encoder_hidden_states=conditioning).sample
            alpha_bar = self.scheduler.alphas_cumprod.to(device)[timesteps].view(B, 1, 1, 1)
            latents = (noisy_latents - torch.sqrt(1 - alpha_bar) * noise_pred) / torch.sqrt(alpha_bar)
        else:
            # Inference: proper iterative reverse diffusion over the scheduler schedule.
            # deterministic DDIM by default; add noise at t=T if stochastic (probabilistic
            # sampling, R7.11). Starts from clean latent optionally re-noised.
            self.scheduler.set_timesteps(self.inference_steps, device=device)
            if stochastic:
                init_t = self.scheduler.timesteps[0]
                noise = torch.randn_like(latents)
                latents = self.scheduler.add_noise(latents, noise, init_t.repeat(B))
            for t in self.scheduler.timesteps:
                noise_pred = self.unet(latents, t, encoder_hidden_states=conditioning).sample
                latents = self.scheduler.step(noise_pred, t, latents).prev_sample
        # decode is NOT under torch.no_grad(): even for a frozen VAE the prediction-MSE
        # gradient must flow THROUGH the frozen decoder to the trainable U-Net (D0.4+D0.5).
        if self.vae_mode == 'direct':
            reconstructed_image = self.autoencoder.decoder(latents)
        elif self.vae_mode in ('frozen', 'trainable'):
            reconstructed_image = self.autoencoder.decode(latents / 0.18215).sample
        else:  # ts_ae (decode() returns a Sample with .sample)
            reconstructed_image = self.autoencoder.decode(latents).sample

        return reconstructed_image

class Model(nn.Module):
    def __init__(self, config, **kwargs):
        super(Model, self).__init__()
        self.task_name = config.task_name
        self.pred_len = config.pred_len
        self.seq_len = config.seq_len
        self.out_dim = config.c_out
        self.align_const = config.align_const
        self.enable_memory_tracking = False
        self.output_type = getattr(config, "output_type", "full")
        config.description = config.content
        print("MMVC Framework - Dataset description:", config.description)
        config.freq_embedding_dim = config.enc_in * config.seq_len + 4
        self.config = config
        
        self.mapping = nn.Linear(config.enc_in, self.out_dim)
        self.mt2v_encoder = MT2VEncoder(config)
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
        # NOTE: the actual text encoder used for conditioning lives inside MMCGUNet
        # (self.diffusion_encoder.text_encoder). A second BERT was previously loaded
        # here as self.text_transformer but never used in forward - removed to save
        # ~110M params of dead weights. (R7.7, METHOD_DIFF Row 9)
        # D5.1 / R3.2 / R7.11: explicit probabilistic objective. A quantile head predicts a set
        # of conditional quantiles from the fused representation and is trained with the pinball
        # loss, so prediction intervals are LEARNED instead of relying on diffusion-sampling
        # spread (which we measured to be ~6x too narrow, PICP@90 0.063). The point forecast
        # remains MSE-trained, so point-accuracy tables stay comparable.
        self.quantiles = tuple(getattr(config, 'quantiles',
                                       (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)))
        self.use_quantile_head = bool(getattr(config, 'use_quantile_head', False))
        if self.use_quantile_head:
            self.quantile_head = nn.Sequential(
                nn.Linear(self.out_dim, self.out_dim * 2), nn.GELU(),
                nn.Linear(self.out_dim * 2, self.out_dim * len(self.quantiles)),
            )
        else:
            self.quantile_head = None
        self.ocd_frequency_processor = FFTTransformer(config)
        self.diffusion_encoder = MMCGUNet(config)
        self.patch_embedding = PatchEmbedding(
            config.d_model, config.patch_len, config.stride, config.padding, config.dropout
        )
        
        self.gate_dim = config.d_fusion
        self.uagf_gate = nn.Sequential(
            nn.Linear(config.c_out * 2, self.gate_dim),
            nn.LayerNorm(self.gate_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(self.gate_dim, self.gate_dim // 2),
            nn.LayerNorm(self.gate_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(self.gate_dim // 2, 2)
        )
        num_heads = 1
        if config.c_out >= 8:
            for i in range(min(8, config.c_out), 0, -1):
                if config.c_out % i == 0:
                    num_heads = i
                    break
        
        self.cross_view_attention = nn.MultiheadAttention(
            embed_dim=config.c_out,
            num_heads=num_heads,
            dropout=0.1
        )
        
        self._init_uagf_weights()
        self._init_weights()
        self._freeze_components()

    @contextmanager
    def timer(self, name):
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
            self.memory_stats[name].append((end_mem - start_mem) / 1024**2)
            print(f"LDM4TS {name}: Time={end-start:.3f}s, Memory={self.memory_stats[name][-1]:.1f}MB")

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
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                except:
                    print(m, "xavier_uniform_ failed")
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
                    
    def _init_uagf_weights(self):
        for module in self.uagf_gate:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        return self.forward(x_enc, x_mark_enc, x_dec, x_mark_dec)

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None, stochastic=False):
        B, L, D = x_enc.shape
        with self.timer("normalization"):
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc = x_enc / stdev
            
        x_enc_t = x_enc.permute(0, 2, 1)
        patches, n_vars = self.patch_embedding(x_enc_t)
        with self.timer("mt2v_transformation"):
            images_seg = self.mt2v_encoder(x_enc_t, method='seg', save_images=self.config.save_images)
            images_gaf = self.mt2v_encoder(x_enc_t, method='gaf', save_images=self.config.save_images)
            images_rp = self.mt2v_encoder(x_enc_t, method='rp', save_images=self.config.save_images)
        if self.output_type == "without_seg":
            images_seg = torch.zeros_like(images_seg)
        if self.output_type == "without_gaf":
            images_gaf = torch.zeros_like(images_gaf)
        if self.output_type == "without_rp":
            images_rp = torch.zeros_like(images_rp)

        multi_view_images = torch.cat([images_seg, images_gaf, images_rp], dim=1)
        
        with self.timer("ocd_processing"):
            use_fc = self.output_type != "without_FC"
            use_tc = self.output_type != "without_TC"
            freq_conditioning = self.ocd_frequency_processor(x_enc.view(B, -1)) if use_fc else None
            # P0.4 TC control (tc_mode): bert | numeric_text | numeric_mlp | none.
            tc_mode = getattr(self.config, 'tc_mode', 'bert')
            text_conditioning = None
            tc_numeric = None
            if use_tc and tc_mode != 'none':
                if tc_mode == 'numeric_mlp':
                    tc_numeric = numeric_statistics(x_enc)  # [B, F], bypass text encoder
                else:
                    text_conditioning = generate_description(
                        x_enc, self.config.description, self.pred_len, self.seq_len,
                        numeric_only=(tc_mode == 'numeric_text'))

        with self.timer("ldm_completion"):
            if self.output_type == 'without_ldm':
                completed_visual_features = multi_view_images
            else:
                completed_visual_features = self.diffusion_encoder(
                    multi_view_images, TC=text_conditioning, FC=freq_conditioning,
                    stochastic=stochastic, TC_numeric=tc_numeric
                )
        
        visual_output_flat = self.output_head(completed_visual_features)
        visual_predictions = visual_output_flat.view(B, self.pred_len, self.out_dim)

        temporal_features, attns = self.temporal_encoder(patches)
        temporal_features = temporal_features.view(-1, n_vars, temporal_features.size(-2), temporal_features.size(-1))
        temporal_features = temporal_features.permute(0, 1, 3, 2)
        temporal_predictions = self.temporal_head(temporal_features).permute(0, 2, 1)
        with self.timer("uagf_fusion"):
            if self.output_type == 'without_TE':
                final_predictions = visual_predictions
            elif self.output_type == 'without_VE':
                final_predictions = temporal_predictions
            elif self.output_type == 'simple_add':
                final_predictions = visual_predictions + temporal_predictions
            else:
                temporal_enhanced, _ = self.cross_view_attention(temporal_predictions, temporal_predictions, temporal_predictions)
                visual_enhanced, _ = self.cross_view_attention(visual_predictions, visual_predictions, visual_predictions)
                temporal_cross, _ = self.cross_view_attention(temporal_enhanced, visual_enhanced, visual_enhanced)
                visual_cross, _ = self.cross_view_attention(visual_enhanced, temporal_enhanced, temporal_enhanced)
                temporal_final = temporal_predictions + 0.1 * temporal_cross
                visual_final = visual_predictions + 0.1 * visual_cross
                gate_input = torch.cat([temporal_final, visual_final], dim=-1)
                gate_logits = self.uagf_gate(gate_input)
                gate_weights = F.softmax(gate_logits, dim=-1)
                final_predictions = gate_weights[:, :, 0:1] * temporal_final + gate_weights[:, :, 1:2] * visual_final
        # Quantile head (D5.1): predict conditional quantiles from the fused (normalized)
        # prediction, then de-normalize with the same statistics. Stored for the loss/eval.
        if self.quantile_head is not None:
            q = self.quantile_head(final_predictions)                       # [B,T,D*Q]
            q = q.view(B, self.pred_len, len(self.quantiles), self.out_dim)
            # enforce monotonicity across quantiles via cumulative softplus offsets
            base = q[:, :, :1, :]
            deltas = F.softplus(q[:, :, 1:, :])
            q = torch.cat([base, base + torch.cumsum(deltas, dim=2)], dim=2)
            sd = stdev[:, 0, :].unsqueeze(1).unsqueeze(2)
            mu = means[:, 0, :].unsqueeze(1).unsqueeze(2)
            self.last_quantiles = q * sd + mu                               # [B,T,Q,D]
        else:
            self.last_quantiles = None

        final_predictions = final_predictions * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        final_predictions = final_predictions + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))

        return final_predictions

    def pinball_loss(self, target):
        """Pinball (quantile) loss on the last forward's quantile predictions. target [B,T,D].
        Trains genuine prediction intervals (D5.1, answers R3.2/R3.3/R7.11)."""
        if self.last_quantiles is None:
            return torch.zeros((), device=target.device)
        q = self.last_quantiles                                             # [B,T,Q,D]
        y = target.unsqueeze(2)                                             # [B,T,1,D]
        levels = torch.tensor(self.quantiles, device=target.device).view(1, 1, -1, 1)
        diff = y - q
        return torch.maximum(levels * diff, (levels - 1.0) * diff).mean()

    @torch.no_grad()
    def predict_quantiles(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        """Return (point [B,T,D], quantiles [B,T,Q,D]) from the learned quantile head."""
        was = self.training
        self.eval()
        point = self.forward(x_enc, x_mark_enc, x_dec, x_mark_dec, mask)
        q = self.last_quantiles
        if was:
            self.train()
        return point, q

    @torch.no_grad()
    def predict_samples(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None,
                        mask=None, num_samples=None):
        """Probabilistic forecasting: draw S stochastic reverse-diffusion trajectories.

        Returns:
            samples: [B, pred_len, D, S] empirical predictive samples.
            mean:    [B, pred_len, D] sample mean (point forecast).
        Uses the diffusion sampler's stochasticity (R7.11). Point training objective is
        MSE (D0.5); stochasticity here comes from re-noising the latent at t=T and the
        reverse trajectory, forming an empirical predictive distribution.
        """
        was_training = self.training
        self.eval()
        S = num_samples if num_samples is not None else getattr(self.config, 'num_samples', 100)
        sample_list = []
        for _ in range(S):
            pred = self.forward(x_enc, x_mark_enc, x_dec, x_mark_dec, mask, stochastic=True)
            sample_list.append(pred.unsqueeze(-1))
        samples = torch.cat(sample_list, dim=-1)
        mean = samples.mean(dim=-1)
        if was_training:
            self.train()
        return samples, mean

    def _freeze_components(self):
        if hasattr(self.diffusion_encoder, 'autoencoder'):
            for param in self.diffusion_encoder.autoencoder.parameters():
                param.requires_grad = False
        if hasattr(self.diffusion_encoder, 'text_encoder') and self.diffusion_encoder.text_encoder is not None:
            for param in self.diffusion_encoder.text_encoder.parameters():
                param.requires_grad = False
        # D0.4: the conditional denoiser (U-Net) is FULLY trainable. It is trained
        # end-to-end by the forecasting MSE (no separate diffusion loss, D0.5).
        for param in self.diffusion_encoder.unet.parameters():
            param.requires_grad = True
        for name, param in self.mt2v_encoder.named_parameters():
            if "input_resize" in name or "normalize" in name:
                param.requires_grad = False

class FlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        hidden_dim = max(nf // 2, target_window)
        self.projection = nn.Sequential(
            nn.Linear(nf, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(head_dropout),
            nn.Linear(hidden_dim, target_window)
        )
        self._init_weights()
        
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.flatten(x)
        x = self.projection(x)
        return x

class OutputHead(nn.Module):
    def __init__(self, config):
        super(OutputHead, self).__init__()
        self.pred_len = config.pred_len
        self.out_dim = config.c_out
        self.conv1 = nn.Conv2d(3, config.pred_len, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(config.pred_len)
        hidden_dim = config.image_size * config.image_size // 4
        self.feature_proj = nn.Sequential(
            nn.Linear(config.image_size * config.image_size, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, self.out_dim)
        )
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(0.1)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        batch_size, channels, height, width = x.size()
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = x.view(batch_size, self.pred_len, -1)
        x = self.feature_proj(x)
        return x