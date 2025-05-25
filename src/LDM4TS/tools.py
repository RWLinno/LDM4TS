import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import inspect
import numpy as np
from PIL import Image
from torchvision.transforms import Resize

#================================ Utilities =================================

def print_trainable_parameters(model, detail=False, nn_name=""):
    """
    Prints the number of trainable and total parameters in a model.

    Args:
        model (torch.nn.Module): The model to inspect.
        detail (bool): If True, prints details of each parameter.
        nn_name (str): Name of the neural network.

    Returns:
        tuple: (trainable_params, all_param)
    """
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
    """
    Checks if tensor contains NaN or Inf values and prints warning if found.
    
    Args:
        tensor (torch.Tensor): The tensor to check.
        name (str): Name for identification in warning message.
        
    Returns:
        bool: True if tensor is stable (no NaN/Inf), False otherwise.
    """
    if torch.isnan(tensor).any() or torch.isinf(tensor).any():
        print(f"Warning: {name} contains NaN or Inf values")
        print(f"Shape: {tensor.shape}")
        print(f"Mean: {tensor.mean()}, Std: {tensor.std()}")
        print(f"Min: {tensor.min()}, Max: {tensor.max()}")
        return False
    return True

def test(tensor):
    """
    Prints various statistics of a tensor.

    Args:
        tensor (torch.Tensor): The tensor to analyze.
    """
    print("Shape:", tensor.shape)
    print("Average:", tensor.mean())
    print("Standard Deviation:", tensor.std())
    print("Minimum:", tensor.min())
    print("Maximum:", tensor.max())
    print("Contains NaN?", torch.isnan(tensor).any())
    print("Contains Inf?", torch.isinf(tensor).any())
    print("Gradient:", tensor.grad)

def safe_resize(size, interpolation):
    """
    Safely creates a Resize transform, handling the 'antialias' parameter if available.

    Args:
        size (int or tuple): Desired output size.
        interpolation (int): Interpolation method.

    Returns:
        torchvision.transforms.Resize: The Resize transform.
    """
    signature = inspect.signature(Resize)
    params = signature.parameters
    if 'antialias' in params:
        return Resize(size, interpolation, antialias=False)
    else:
        return Resize(size, interpolation)

def normalization(x, norm_const=1.):
    """
    Normalizes time series data using mean and standard deviation.
    
    Args:
        x (torch.Tensor): Input tensor.
        norm_const (float): Normalization constant.
        
    Returns:
        tuple: (normalized_x, means, std)
    """
    means = x.mean(1, keepdim=True).detach()
    x = x - means
    std = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5)
    std /= norm_const
    x = x / std
    return (x - means) / std, means, std

def denormalization(y, means, std, padding=0):
    """
    Reverses the normalization process.
    
    Args:
        y (torch.Tensor): Normalized tensor.
        means (torch.Tensor): Mean values used in normalization.
        std (torch.Tensor): Standard deviation values used in normalization.
        padding (int): Padding length.
        
    Returns:
        torch.Tensor: Denormalized tensor.
    """
    y = y * (std.repeat(1, padding, 1))
    y = y + (means.repeat(1, padding, 1))
    return y

def reshape_to_image(embedding, channels=3, height=16, width=16):
    """
    Reshapes the embedding tensor to image format.

    Args:
        embedding (torch.Tensor): Embedding tensor of shape (B, D).
        channels (int): Number of channels.
        height (int): Height of the image.
        width (int): Width of the image.

    Returns:
        torch.Tensor: Reshaped image tensor of shape (B, C, H, W).
    """
    B, D = embedding.shape
    assert D == channels * height * width, "Embedding dimensions do not match image size."
    images = embedding.view(B, channels, height, width)
    return images

def reshape_from_image(images):
    """
    Reshapes image tensor to embedding format.

    Args:
        images (torch.Tensor): Image tensor of shape (B, C, H, W).

    Returns:
        torch.Tensor: Reshaped embedding tensor of shape (B, C*H*W).
    """
    B, C, H, W = images.shape
    embedding = images.view(B, C * H * W)
    return embedding

def calculate_lags(x_enc, top_k):
    """
    Calculates the top_k lags based on cross-correlation.

    Args:
        x_enc (torch.Tensor): Encoded input tensor of shape (B, T, C).
        top_k (int): Number of top lags to return.

    Returns:
        torch.Tensor: Tensor containing the top_k lags for each batch.
    """
    q_fft = torch.fft.rfft(x_enc.permute(0, 2, 1).contiguous(), dim=-1)
    k_fft = torch.fft.rfft(x_enc.permute(0, 2, 1).contiguous(), dim=-1)
    res = q_fft * torch.conj(k_fft)
    corr = torch.fft.irfft(res, dim=-1)
    mean_value = torch.mean(corr, dim=1)
    _, lags = torch.topk(mean_value, top_k, dim=-1)
    return lags

def generate_description(x_enc, description, pred_len, seq_len, top_k=5):
    """
    Generates textual prompts for a language model based on time series data.

    Args:
        x_enc (torch.Tensor): Time series data tensor of shape [B, T, d_model].
        description (str): Description of the dataset.
        pred_len (int): Prediction length.
        seq_len (int): Input sequence length.
        top_k (int): Number of top lags to include, default is 5.

    Returns:
        list: List of generated textual prompts for each batch.
    """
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

def save_images(save_dir, images, batch_idx):
    """
    Saves a batch of images to the specified directory.

    Args:
        save_dir (str): Directory to save images.
        images (torch.Tensor): Batch of image tensors.
        batch_idx (int): Index of the batch.
    """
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