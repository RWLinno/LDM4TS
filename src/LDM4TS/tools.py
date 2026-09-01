import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import inspect
import numpy as np
from PIL import Image
from torchvision.transforms import Resize

def print_trainable_parameters(model, detail=False, nn_name=""):
    trainable_params = 0
    all_param = 0
    for name, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
        if detail:
            print(f"Layer name: {name}, Shape: {param.shape}, Num elements: {param.numel()}, Requires grad: {param.requires_grad}")
    if all_param > 0:
        trainable_percentage = 100 * trainable_params / all_param
        print(f"{nn_name} Trainable Params: {trainable_params} || All Params: {all_param} || Trainable%: {trainable_percentage:.2f}%")
    else:
        print(f"{nn_name} has zero parameters.")
    
    return trainable_params, all_param

def check_numerical_stability(tensor, name=""):
    if torch.isnan(tensor).any() or torch.isinf(tensor).any():
        print(f"Warning: {name} contains NaN or Inf values")
        print(f"Shape: {tensor.shape}")
        print(f"Mean: {tensor.mean()}, Std: {tensor.std()}")
        print(f"Min: {tensor.min()}, Max: {tensor.max()}")
        return False
    return True

def test(tensor):
    print("Shape:", tensor.shape)
    print("Average:", tensor.mean())
    print("Standard Deviation:", tensor.std())
    print("Minimum:", tensor.min())
    print("Maximum:", tensor.max())
    print("Contains NaN?", torch.isnan(tensor).any())
    print("Contains Inf?", torch.isinf(tensor).any())
    print("Gradient:", tensor.grad)

def safe_resize(size, interpolation):
    signature = inspect.signature(Resize)
    params = signature.parameters
    if 'antialias' in params:
        return Resize(size, interpolation, antialias=False)
    else:
        return Resize(size, interpolation)

def normalization(x, norm_const=1.):
    means = x.mean(1, keepdim=True).detach()
    x = x - means
    std = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5)
    std /= norm_const
    x = x / std
    return (x - means) / std, means, std

def denormalization(y, means, std, padding=0):
    y = y * (std.repeat(1, padding, 1))
    y = y + (means.repeat(1, padding, 1))
    return y

def reshape_to_image(embedding, channels=3, height=16, width=16):
    B, D = embedding.shape
    assert D == channels * height * width, "Embedding dimensions do not match image size."
    images = embedding.view(B, channels, height, width)
    return images

def reshape_from_image(images):
    B, C, H, W = images.shape
    embedding = images.view(B, C * H * W)
    return embedding

def calculate_lags(x_enc, top_k):
    q_fft = torch.fft.rfft(x_enc.permute(0, 2, 1).contiguous(), dim=-1)
    k_fft = torch.fft.rfft(x_enc.permute(0, 2, 1).contiguous(), dim=-1)
    res = q_fft * torch.conj(k_fft)
    corr = torch.fft.irfft(res, dim=-1)
    mean_value = torch.mean(corr, dim=1)
    _, lags = torch.topk(mean_value, top_k, dim=-1)
    return lags

def generate_description(x_enc, description, pred_len, seq_len, top_k=5, numeric_only=False):
    """Build per-window text prompts from the OBSERVED input window only (no target -> no
    leakage, R1.4). numeric_only=True (P0.4 R1.3/R7.7) strips all natural language and keeps
    only the numeric statistics, to test whether the signal is semantic or numeric."""
    min_values = torch.min(x_enc, dim=1)[0]
    max_values = torch.max(x_enc, dim=1)[0]
    medians = torch.median(x_enc, dim=1).values
    lags = calculate_lags(x_enc, top_k)
    trends = x_enc.diff(dim=1).sum(dim=1)

    prompts = []
    for b in range(x_enc.shape[0]):
        min_values_str = str(min_values[b].tolist()[0])
        max_values_str = str(max_values[b].tolist()[0])
        median_values_str = str(medians[b].tolist()[0])
        lags_values_str = str(lags[b].tolist())
        trend_direction = "upward" if trends[b].mean() > 0 else "downward"

        if numeric_only:
            # No natural-language semantics: numbers + minimal tokens only.
            prompt = (
                f"{min_values_str} {max_values_str} {median_values_str} "
                f"{1 if trends[b].mean() > 0 else 0} {lags_values_str} "
                f"{seq_len} {pred_len}"
            )
        else:
            prompt = (
                f"<|start_prompt|>Dataset description: {description}"
                f"Task description: forecast the next {str(pred_len)} steps given the previous {str(seq_len)} steps information; "
                "Input statistics: "
                f"min value {min_values_str}, "
                f"max value {max_values_str}, "
                f"median value {median_values_str}, "
                f"the trend of input is {trend_direction}, "
                f"top {top_k} lags are: {lags_values_str}<|<end_prompt>|>"
            )
        prompts.append(prompt)

    return prompts


def numeric_statistics(x_enc, top_k=5):
    """Return a per-sample numeric feature vector [B, F] of the SAME statistics used in the
    text prompt (min/max/median/trend/top-k lags), for the numeric-MLP TC control (R7.7)."""
    min_v = torch.min(x_enc, dim=1)[0]           # [B, D]
    max_v = torch.max(x_enc, dim=1)[0]
    med_v = torch.median(x_enc, dim=1).values
    trend = x_enc.diff(dim=1).sum(dim=1)          # [B, D]
    lags = calculate_lags(x_enc, top_k).float()   # [B, top_k]
    feats = torch.cat([min_v, max_v, med_v, trend, lags], dim=1)
    return feats

def save_images(save_dir, images, batch_idx):
    for i, img_tensor in enumerate(images):
        img_tensor = img_tensor.cpu().numpy().transpose(1, 2, 0) * 255
        img_tensor = img_tensor.astype(np.uint8)
        img = Image.fromarray(img_tensor)
        img.save(os.path.join(save_dir, f"image_{batch_idx}_{i}.png"))

class Transpose(nn.Module):
    def __init__(self, *dims, contiguous=False): 
        super().__init__()
        self.dims, self.contiguous = dims, contiguous

    def forward(self, x):
        if self.contiguous: 
            return x.transpose(*self.dims).contiguous()
        else: 
            return x.transpose(*self.dims)