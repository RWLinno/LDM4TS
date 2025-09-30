import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
try:
    from .model import Model as BaseModel
except ImportError:
    from model import Model as BaseModel

class Model(BaseModel):
    def __init__(self, config, **kwargs):
        super(Model, self).__init__(config, **kwargs)
        self.prob_forecasting = getattr(config, 'prob_forecasting', False)
        self.num_samples = getattr(config, 'num_samples', 100)
        self.uncertainty_method = getattr(config, 'uncertainty_method', 'diffusion')
        self.pred_noise_level = getattr(config, 'pred_noise_level', 0.05)
        
    def probabilistic_forecast(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        if not self.prob_forecasting:
            return self.forward(x_enc, x_mark_enc, x_dec, x_mark_dec, mask)
        
        B, L, D = x_enc.shape
        samples = []
        
        if self.uncertainty_method == 'diffusion':
            for _ in range(self.num_samples):
                with torch.no_grad():
                    sample = self._sample_with_diffusion(x_enc, x_mark_enc, x_dec, x_mark_dec, mask)
                    samples.append(sample)
        elif self.uncertainty_method == 'dropout':
            self.train()
            for _ in range(self.num_samples):
                with torch.no_grad():
                    sample = self.forward(x_enc, x_mark_enc, x_dec, x_mark_dec, mask)
                    samples.append(sample)
            self.eval()
        else:
            for _ in range(self.num_samples):
                noise = torch.randn_like(x_enc) * self.pred_noise_level
                noisy_input = x_enc + noise
                with torch.no_grad():
                    sample = self.forward(noisy_input, x_mark_enc, x_dec, x_mark_dec, mask)
                    samples.append(sample)
        
        samples = torch.stack(samples, dim=0)
        mean_pred = samples.mean(dim=0)
        std_pred = samples.std(dim=0)
        
        return {
            'mean': mean_pred,
            'std': std_pred,
            'samples': samples,
            'quantiles': {
                'q10': torch.quantile(samples, 0.1, dim=0),
                'q25': torch.quantile(samples, 0.25, dim=0),
                'q50': torch.quantile(samples, 0.5, dim=0),
                'q75': torch.quantile(samples, 0.75, dim=0),
                'q90': torch.quantile(samples, 0.9, dim=0),
            }
        }
    
    def _sample_with_diffusion(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        B, L, D = x_enc.shape
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc = x_enc / stdev
        
        x_enc_t = x_enc.permute(0, 2, 1)
        patches, n_vars = self.patch_embedding(x_enc_t)
        
        images_seg = self.mt2v_encoder(x_enc_t, method='seg', save_images=False)
        images_gaf = self.mt2v_encoder(x_enc_t, method='gaf', save_images=False)
        images_rp = self.mt2v_encoder(x_enc_t, method='rp', save_images=False)
        
        multi_view_images = torch.cat([images_seg, images_gaf, images_rp], dim=1)
        freq_conditioning = self.ocd_frequency_processor(x_enc.view(B, -1))
        
        noise_scale = torch.randn(1, device=x_enc.device) * 0.1 + 1.0
        noisy_images = multi_view_images + torch.randn_like(multi_view_images) * noise_scale * 0.05
        
        completed_visual_features = self.diffusion_encoder(noisy_images, TC=None, FC=freq_conditioning)
        visual_output_flat = self.output_head(completed_visual_features)
        visual_predictions = visual_output_flat.view(B, self.pred_len, self.out_dim)
        
        temporal_features, _ = self.temporal_encoder(patches)
        temporal_features = temporal_features.view(-1, n_vars, temporal_features.size(-2), temporal_features.size(-1))
        temporal_features = temporal_features.permute(0, 1, 3, 2)
        temporal_predictions = self.temporal_head(temporal_features).permute(0, 2, 1)
        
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
        
        final_predictions = final_predictions * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        final_predictions = final_predictions + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        
        return final_predictions
    
    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        if self.prob_forecasting:
            return self.probabilistic_forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        else:
            return self.forward(x_enc, x_mark_enc, x_dec, x_mark_dec)