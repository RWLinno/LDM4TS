import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from src.LDM4TS.model_prob import TimeSeriesPixelEncoder
from types import SimpleNamespace
import random

def generate_sine_wave(seq_len, num_channels, frequency=5, phase=0, noise_level=0.1):
    """Generate a sine wave with random frequency and phase."""
    t = np.linspace(0, 4 * np.pi, seq_len)
    base_series = np.sin(frequency * t + phase)
    
    # Add some noise to make it more realistic
    noise = np.random.normal(0, noise_level, seq_len)
    base_series = base_series + noise
    
    # Expand to multiple channels
    series = np.array([base_series * (0.8 + 0.4 * random.random()) for _ in range(num_channels)])
    return series.T  # [seq_len, channels]

def generate_sample_batch(batch_size=4, seq_len=96, num_channels=7):
    """Generate a batch of sample time series."""
    batch = []
    for i in range(batch_size):
        frequency = 1 + 10 * random.random()  # Random frequency between 1-11
        phase = 2 * np.pi * random.random()   # Random phase
        series = generate_sine_wave(seq_len, num_channels, frequency, phase)
        batch.append(series)
    return np.array(batch)  # [batch_size, seq_len, channels]

def test_visual_transformations():
    """
    测试时序数据的视觉转换方法，包括STFT频谱图生成
    
    使用方法:
    1. 确保已经修改了model_prob.py文件，添加了对STFT方法的支持
    2. 运行此脚本，图像将保存在image_visualization目录下
    3. 图像保存使用模型原有的save_images方法
    """
    # Create output directory
    os.makedirs("image_visualization", exist_ok=True)
    
    # Configuration
    config = SimpleNamespace(
        image_size=64,
        periodicity=12,
        interpolation="bilinear",
        save_debug_images=True,
        # STFT specific parameters
        stft_window_size=64,
        stft_hop_length=8,
        use_log_scale=True,
        # RP parameters
        rp_threshold='point',
        rp_percentage=10,
        # GAF parameters
        gaf_method='summation'
    )
    
    # Initialize encoder
    encoder = TimeSeriesPixelEncoder(config)
    
    # Generate sample data
    batch_size = 4
    seq_len = 96
    num_channels = 7
    
    batch_data = generate_sample_batch(batch_size, seq_len, num_channels)
    x = torch.tensor(batch_data, dtype=torch.float32)
    
    # Test all transformation methods and save visualization
    methods = ['seg', 'gaf', 'rp', 'stft']
    
    print("Testing all transformation methods...")
    print("Images will be saved to 'image_visualization' directory using model's save_images method")
    
    # 单独测试每种方法
    for method in methods:
        print(f"\nTesting {method.upper()} transformation...")
        
        # Apply transformation and save images using model's built-in save_images functionality
        result = encoder(x, method=method, save_images=True)
        
        print(f"  Output shape: {result.shape}")
    
    # 创建所有方法的比较网格
    print("\nCreating comparison grid of all methods...")
    plt.figure(figsize=(16, 4))
    
    for i, method in enumerate(methods):
        plt.subplot(1, 4, i+1)
        
        # Reapply transformation without saving
        result = encoder(x, method=method, save_images=False)
        
        # Show the first batch item
        plt.imshow(result[0, 0].detach().numpy(), cmap='viridis')
        plt.title(f"{method.upper()}")
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig("image_visualization/all_transformations_comparison.png", dpi=150)
    plt.close()
    
    print("\nDone! Check 'image_visualization' directory for results")

if __name__ == "__main__":
    test_visual_transformations() 