import torch
import numpy as np
import time
import argparse
import matplotlib.pyplot as plt
from collections import defaultdict
import os
import sys

# Setup the correct path for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.dirname(current_dir)
project_root = os.path.dirname(src_dir)

# Add relevant paths to sys.path
if src_dir not in sys.path:
    sys.path.append(src_dir)
if project_root not in sys.path:
    sys.path.append(project_root)

# Check for layers module
try:
    import importlib.util
    layers_spec = importlib.util.find_spec('layers', [src_dir])
    if layers_spec is None:
        print("\033[91mERROR: 'layers' module not found!\033[0m")
        print("Please make sure the 'layers' module is available in one of these locations:")
        print(f" - {src_dir}")
        print(f" - {project_root}")
        print("\nIf 'layers' is in another location, please modify sys.path accordingly.")
        sys.exit(1)
except ImportError:
    pass

# Import after path setup
from projects.rwl.LDM4TS.src.LDM4TS.model_prob import TimeSeriesPixelEncoder, Model
from data_provider.data_factory import data_provider
from utils.tools import EarlyStopping, adjust_learning_rate, visual
from utils.metrics import metric

class Config:
    """Mock config object for testing"""
    def __init__(self):
        # Basic parameters
        self.image_size = 64
        self.periodicity = 8
        self.interpolation = "bilinear"
        self.save_images = True
        self.save_debug_images = True
        
        # Performance optimization flags
        self.use_fast_mode = True
        self.mtf_downsample_threshold = 100
        
        # GAF parameters
        self.gaf_method = 'summation'
        
        # RP parameters
        self.rp_threshold = 'point'
        self.rp_percentage = 10
        self.rp_dimension = 1
        self.rp_time_delay = 1
        
        # STFT parameters
        self.stft_window_size = 128
        self.stft_hop_length = 32
        
        # Wavelet parameters
        self.wavelet_type = 'morl'
        self.use_log_scale = True
        
        # For mel filterbank
        self.use_mel = False
        self.num_filters = 10
        
        # Model parameters
        self.pred_len = 96
        self.c_out = 7
        self.task_name = 'long_term_forecast'
        self.seq_len = 96
        self.content = "ETT dataset"
        self.d_model = 512
        self.d_ff = 768
        self.d_ldm = 256
        self.n_heads = 8
        self.e_layers = 2
        self.dropout = 0.1
        self.activation = 'gelu'
        self.output_attention = False
        self.factor = 5
        self.embed = 'timeF'
        self.freq = 'h'
        self.unet_layers = 2
        self.align_const = 0
        self.freeze_ldm = True
        self.beta_start = 0.0001
        self.beta_end = 0.02
        self.num_timesteps = 1000
        self.patch_len = 16
        self.stride = 8
        self.padding = 0
        self.d_fusion = 128
        self.enc_in = 7


def generate_synthetic_data(batch_size=8, seq_len=96, num_features=7):
    """生成测试用的合成时间序列数据"""
    # 创建一些模拟的时间序列数据
    data = torch.randn(batch_size, seq_len, num_features)
    
    # 添加一些模式使其更像真实时间序列
    t = torch.linspace(0, 2*np.pi, seq_len).unsqueeze(0).unsqueeze(-1)
    trends = torch.cumsum(0.1 * torch.randn(batch_size, 1, num_features), dim=1)
    seasonality = torch.sin(t) + 0.5 * torch.sin(2*t) + 0.2 * torch.sin(5*t)
    data = trends + 2 * seasonality + 0.5 * data  # 趋势 + 季节性 + 噪声
    
    return data


def benchmark_all_encoders(config, runs=3, device='cpu'):
    """测试所有转换方法的效率"""
    print("\n===== Benchmarking All Encoding Methods =====")
    
    # 创建编码器
    encoder = TimeSeriesPixelEncoder(config).to(device)
    
    # 生成模拟数据
    data = generate_synthetic_data(batch_size=8).to(device)
    
    # 所有可用方法
    methods = ['seg', 'gaf', 'rp', 'stft', 'wavelet', 'mel', 'mtf']
    times = defaultdict(list)
    
    # 运行基准测试
    for method in methods:
        print(f"\nTesting method: {method}")
        
        for run in range(runs):
            # 清理CUDA缓存
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                
            start_time = time.time()
            with torch.no_grad():
                result = encoder(data, method=method, save_images=config.save_images)
            
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                
            end_time = time.time()
            exec_time = end_time - start_time
            times[method].append(exec_time)
            
            print(f"  Run {run+1}/{runs}: {exec_time:.4f} seconds")
    
    # 计算平均时间并排序
    avg_times = {method: np.mean(times[method]) for method in methods}
    sorted_methods = sorted(avg_times.items(), key=lambda x: x[1])
    
    print("\n===== Results (from fastest to slowest) =====")
    for method, avg_time in sorted_methods:
        print(f"{method}: {avg_time:.4f} seconds")
    
    return avg_times, encoder, data


def test_stacked_methods(encoder, data, methods, device='cpu'):
    """测试堆叠多种转换方法的输出"""
    print("\n===== Testing Stacked Methods =====")
    
    all_outputs = []
    
    # 生成每种方法的输出
    for method in methods:
        output = encoder(data, method=method)
        all_outputs.append(output)
        print(f"Generated output for {method}, shape: {output.shape}")
    
    # 在通道维度上堆叠所有输出
    stacked_output = torch.cat(all_outputs, dim=1)
    print(f"Stacked output shape: {stacked_output.shape}")
    
    # 可视化堆叠结果
    if encoder.save_images:
        save_dir = "image_visualization"
        os.makedirs(save_dir, exist_ok=True)
        
        # 保存第一个批次的图像
        img_tensor = stacked_output[0].cpu().numpy()
        img_tensor = np.transpose(img_tensor, (1, 2, 0))
        img_tensor = (img_tensor * 255).clip(0, 255).astype(np.uint8)
        
        plt.figure(figsize=(10, 10))
        plt.imshow(img_tensor)
        plt.title("Stacked Method Result")
        plt.savefig(os.path.join(save_dir, "stacked_output.png"))
        
    return stacked_output


def test_prediction_with_stacked_methods(config, device='cpu'):
    """测试使用堆叠方法进行预测效果"""
    print("\n===== Testing Prediction with Stacked Methods =====")
    
    # 创建模型
    model = Model(config).to(device)
    
    # 创建测试数据
    x_enc = generate_synthetic_data(batch_size=8).to(device)
    
    # 运行原始模型前向传播
    with torch.no_grad():
        # 使用默认方法进行一次预测
        print("运行默认方法组合预测...")
        model.output_type = "full"  # 使用所有模态
        try:
            output_original = model(x_enc)
            print(f"默认预测成功，输出形状: {output_original.shape}")
        except Exception as e:
            print(f"默认预测失败: {str(e)}")
            print("继续测试自定义方法组合...")
        
        # 使用不同的方法组合
        combinations = [
            ["seg", "gaf", "rp"],  # 原始组合
            ["seg", "gaf", "mtf"],  # 替换RP为MTF
            ["seg", "rp", "mtf"],   # 替换GAF为MTF
            ["mtf", "gaf", "rp"],   # 替换SEG为MTF
            ["mel", "gaf", "rp"],   # 替换SEG为MEL
            ["seg", "mel", "rp"],   # 替换GAF为MEL
            ["seg", "gaf", "mel"],  # 替换RP为MEL
            ["wavelet", "gaf", "rp"] # 替换SEG为WAVELET
        ]
        
        # 测试不同的组合
        results = {}
        for combo in combinations:
            combo_name = "+".join(combo)
            print(f"\n测试组合: {combo_name}")
            
            try:
                # 实际使用组合方法进行预测
                output = model(x_enc, transformation_methods=combo)
                
                # 记录结果
                results[combo_name] = {
                    "shape": output.shape,
                    "methods": combo,
                    "success": True
                }
                
                print(f"预测成功，输出形状: {output.shape}")
            except Exception as e:
                print(f"预测失败: {str(e)}")
                results[combo_name] = {
                    "methods": combo,
                    "success": False,
                    "error": str(e)
                }
        
        # 输出小结
        print("\n预测测试结果汇总:")
        for combo_name, result in results.items():
            if result["success"]:
                print(f"✓ {combo_name}: 预测成功，输出形状 {result['shape']}")
            else:
                print(f"✗ {combo_name}: 预测失败，错误: {result['error'][:50]}...")
    
    return results


def plot_benchmark_results(avg_times):
    """绘制基准测试结果图表"""
    methods = list(avg_times.keys())
    times = list(avg_times.values())
    
    # 排序
    sorted_indices = np.argsort(times)
    sorted_methods = [methods[i] for i in sorted_indices]
    sorted_times = [times[i] for i in sorted_indices]
    
    plt.figure(figsize=(12, 6))
    bars = plt.bar(sorted_methods, sorted_times, color='skyblue')
    
    # 添加数值标签
    for bar, time_val in zip(bars, sorted_times):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{time_val:.4f}s',
                ha='center', va='bottom', rotation=0)
    
    plt.xlabel('Transformation Method')
    plt.ylabel('Average Execution Time (seconds)')
    plt.title('Time Series to Image Transformation Methods - Performance Comparison')
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    # 保存图表
    save_dir = "image_visualization"
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, "benchmark_results.png"))
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Test Time Series Encoders')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                      help='device to run tests on (cuda/cpu)')
    parser.add_argument('--runs', type=int, default=3, help='number of runs for benchmark')
    args = parser.parse_args()
    
    device = args.device
    print(f"Running tests on {device}")
    
    # 配置
    config = Config()
    
    # 测试所有转换方法的效率
    avg_times, encoder, data = benchmark_all_encoders(config, runs=args.runs, device=device)
    
    # 绘制基准测试结果
    plot_benchmark_results(avg_times)
    
    # 测试堆叠方法
    fastest_methods = sorted(avg_times.items(), key=lambda x: x[1])[:3]
    fastest_method_names = [method for method, _ in fastest_methods]
    print(f"\nTesting with fastest methods: {fastest_method_names}")
    stacked_output = test_stacked_methods(encoder, data, fastest_method_names, device=device)
    
    # 测试预测效果
    test_prediction_with_stacked_methods(config, device=device)
    
    print("\nAll tests completed!") 