import torch
import numpy as np
import time
import matplotlib.pyplot as plt
import os
import sys
from tqdm import tqdm

# Setup the correct path for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.dirname(current_dir)
project_root = os.path.dirname(src_dir)

# Add relevant paths to sys.path
if src_dir not in sys.path:
    sys.path.append(src_dir)
if project_root not in sys.path:
    sys.path.append(project_root)

# Import after path setup
from projects.rwl.LDM4TS.src.LDM4TS.model_prob import Model, TimeSeriesPixelEncoder
from LDM4TS.test_encoders import Config, generate_synthetic_data
from utils.metrics import metric

class StackingTester:
    """用于测试不同转换方法组合预测效果的类"""
    
    def __init__(self, config=None, device='cuda' if torch.cuda.is_available() else 'cpu'):
        """初始化测试器"""
        self.device = device
        self.config = config or Config()
        self.model = Model(self.config).to(self.device)
        print(f"Model initialized on {self.device}")
        
        # 生成测试数据 - 使用更多样本以获取更可靠的评估
        self.test_data = generate_synthetic_data(batch_size=16, seq_len=96, num_features=7).to(self.device)
        self.test_targets = self._generate_targets()
        
        # 定义需要测试的方法组合
        self.method_combinations = [
            ['seg', 'gaf', 'rp'],      # 原始组合
            ['seg', 'gaf', 'mtf'],     # 替换RP为MTF
            ['seg', 'rp', 'mtf'],      # 替换GAF为MTF
            ['mtf', 'gaf', 'rp'],      # 替换SEG为MTF
            ['seg', 'mel', 'rp'],      # 替换GAF为MEL
            ['seg', 'gaf', 'mel'],     # 替换RP为MEL
            ['mel', 'mtf', 'rp'],      # 两个新方法+RP
            ['seg', 'wavelet', 'rp'],  # 替换GAF为Wavelet
            ['wavelet', 'gaf', 'rp'],  # 替换SEG为Wavelet
            ['stft', 'gaf', 'rp'],     # 替换SEG为STFT
            ['seg', 'stft', 'rp'],     # 替换GAF为STFT
            ['seg', 'gaf', 'stft'],    # 替换RP为STFT
            ['stft', 'mtf', 'mel'],    # 全新组合
            ['wavelet', 'stft', 'mel'] # 全新组合
        ]
        
        # 也测试单一方法效果
        self.single_methods = [
            ['seg'], ['gaf'], ['rp'], ['mtf'], ['mel'], ['stft'], ['wavelet']
        ]
        
        self.results_dir = os.path.join(os.getcwd(), "stacking_results")
        os.makedirs(self.results_dir, exist_ok=True)
        
    def _generate_targets(self):
        """生成合成的目标数据进行评估"""
        # 为了测试，我们使用输入后面的一部分作为"预测目标"
        # 这只是为了测试模型对不同方法组合的响应，而不是真实预测性能
        x = self.test_data.clone()
        
        # 生成与预测长度相同的合成目标
        targets = torch.zeros(x.shape[0], self.config.pred_len, x.shape[2], device=self.device)
        
        # 简单的继续趋势和季节性模式
        for i in range(self.config.pred_len):
            # 线性趋势 + 季节性分量 + 噪声
            shift = 0.1 * i
            targets[:, i, :] = x[:, -1, :] + shift + 0.5 * torch.sin(torch.tensor(i/10.0)) + 0.1 * torch.randn_like(x[:, 0, :])
            
        return targets
    
    def run_combinations_test(self):
        """测试所有组合的预测效果"""
        print("===== Testing Prediction Performance with Different Method Combinations =====")
        
        # 收集结果
        all_results = {}
        
        # 测试标准组合
        print("\nEvaluating standard method combinations...")
        for combo in tqdm(self.method_combinations):
            combo_name = "+".join(combo)
            metrics = self._evaluate_combo(combo)
            all_results[combo_name] = metrics
        
        # 测试单一方法
        print("\nEvaluating single methods...")
        for method in tqdm(self.single_methods):
            metrics = self._evaluate_combo(method)
            all_results[method[0]] = metrics
            
        # 打印结果
        self._print_results(all_results)
        
        # 绘制结果图表
        self._plot_results(all_results)
        
        return all_results
    
    def _evaluate_combo(self, methods):
        """评估特定组合的预测效果"""
        with torch.no_grad():
            # 使用指定的转换方法组合
            predictions = self.model(self.test_data, transformation_methods=methods)
            
            # 计算评估指标
            pred_np = predictions.detach().cpu().numpy()
            target_np = self.test_targets.detach().cpu().numpy()
            
            mae, mse, rmse, mape, mspe = metric(pred_np, target_np)
            
            return {
                'mae': mae,
                'mse': mse,
                'rmse': rmse,
                'mape': mape,
                'methods': methods
            }
    
    def _print_results(self, results):
        """打印所有测试结果"""
        print("\n===== Results Summary =====")
        print("\nRanked by MAE (Mean Absolute Error):")
        
        # 按MAE排序
        sorted_by_mae = sorted(results.items(), key=lambda x: x[1]['mae'])
        
        for name, metrics in sorted_by_mae:
            methods = "+".join(metrics['methods']) if isinstance(metrics['methods'], list) else metrics['methods']
            print(f"{name}: MAE={metrics['mae']:.4f}, MSE={metrics['mse']:.4f}, RMSE={metrics['rmse']:.4f}")
            
        # 保存结果到文件
        with open(os.path.join(self.results_dir, "stacking_results.txt"), "w") as f:
            f.write("===== Stacking Test Results =====\n\n")
            f.write("Ranked by MAE (Mean Absolute Error):\n")
            
            for name, metrics in sorted_by_mae:
                methods = "+".join(metrics['methods']) if isinstance(metrics['methods'], list) else metrics['methods']
                f.write(f"{name}: MAE={metrics['mae']:.4f}, MSE={metrics['mse']:.4f}, RMSE={metrics['rmse']:.4f}\n")
    
    def _plot_results(self, results):
        """绘制测试结果图表"""
        # 按MAE排序
        sorted_by_mae = sorted(results.items(), key=lambda x: x[1]['mae'])
        names = [name for name, _ in sorted_by_mae]
        mae_values = [metrics['mae'] for _, metrics in sorted_by_mae]
        
        # 创建柱状图
        plt.figure(figsize=(14, 8))
        bars = plt.bar(names, mae_values, color='skyblue')
        
        # 添加数值标签
        for bar, val in zip(bars, mae_values):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{val:.4f}',
                    ha='center', va='bottom', rotation=90, fontsize=8)
        
        plt.xlabel('Method Combinations')
        plt.ylabel('MAE (Mean Absolute Error)')
        plt.title('Prediction Performance Comparison with Different Method Combinations')
        plt.xticks(rotation=90)
        plt.tight_layout()
        
        # 保存图表
        plt.savefig(os.path.join(self.results_dir, "stacking_mae_comparison.png"))
        
        # 创建多指标对比图
        metrics_to_plot = ['mae', 'mse', 'rmse']
        
        # 只选择top 10用于可视化
        top_10 = sorted_by_mae[:10]
        names = [name for name, _ in top_10]
        
        # 为每种指标创建一个子图
        fig, axes = plt.subplots(len(metrics_to_plot), 1, figsize=(14, 12), sharex=True)
        
        for i, metric_name in enumerate(metrics_to_plot):
            values = [metrics[metric_name] for _, metrics in top_10]
            bars = axes[i].bar(names, values, color='skyblue')
            
            # 添加数值标签
            for bar, val in zip(bars, values):
                height = bar.get_height()
                axes[i].text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                        f'{val:.4f}',
                        ha='center', va='bottom', rotation=90, fontsize=8)
            
            axes[i].set_ylabel(metric_name.upper())
            axes[i].set_title(f'{metric_name.upper()} Comparison')
            
        plt.xlabel('Method Combinations')
        plt.xticks(rotation=90)
        plt.tight_layout()
        
        # 保存多指标图表
        plt.savefig(os.path.join(self.results_dir, "stacking_metrics_comparison.png"))
        
        print(f"Results saved to {self.results_dir}")

if __name__ == "__main__":
    # 测试不同转换方法堆叠的效果
    print("Initializing stacking test...")
    tester = StackingTester()
    results = tester.run_combinations_test()
    print("Stacking test completed!") 