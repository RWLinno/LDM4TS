# LDM4TS 概率预测功能

本文档介绍了LDM4TS模型新增的概率预测功能，包括使用方法、主要参数和评估指标。

## 1. 功能概述

LDM4TS现在支持概率预测，可以生成未来时间序列的分布而不仅是点预测，这对于以下场景特别有用：
- 风险评估和管理
- 不确定性量化
- 极端值预测
- 决策支持系统

提供了三种不同的不确定性估计方法：
1. **扩散采样** (`diffusion`): 利用扩散模型的随机生成能力
2. **蒙特卡洛Dropout** (`dropout`): 通过在推理时保持dropout激活来实现
3. **集成方法** (`ensemble`): 通过添加不同程度的随机扰动生成伪集成

## 2. 使用方法

### 2.1 开启概率预测

在模型配置中设置以下参数：
```python
args.prob_forecasting = True  # 启用概率预测
args.num_samples = 100        # 生成样本数量
args.uncertainty_method = 'diffusion'  # 不确定性估计方法
args.pred_noise_level = 0.05  # 预测噪声水平
```

### 2.2 生成概率预测

使用`predict_samples`方法生成概率预测:
```python
# 返回 [batch_size, pred_len, features, num_samples] 和 [batch_size, pred_len, features]
samples, pred = model.predict_samples(x_enc, x_mark_enc, x_dec, x_mark_dec)
```

### 2.3 计算分位数

计算分位数可以得到预测区间:
```python
import numpy as np

# 样本形状 [batch_size, pred_len, features, num_samples]
samples_np = samples.cpu().numpy()

# 计算95%置信区间
lower_bound = np.percentile(samples_np, 2.5, axis=3)  # 下界 (2.5%)
upper_bound = np.percentile(samples_np, 97.5, axis=3)  # 上界 (97.5%)

# 计算中位数
median = np.percentile(samples_np, 50, axis=3)
```

## 3. 评估指标

### 3.1 连续排序概率分数 (CRPS)

CRPS测量预测分布与观测值之间的差异。值越小表示预测分布越好。

```python
from utils.metrics import CRPS
crps_value = CRPS(samples, targets)
```

### 3.2 量化区间覆盖误差 (QICE)

QICE评估预测分布的校准程度。值越小表示校准越好。

```python
from utils.metrics import QICE
qice_value = QICE(samples, targets, n_bins=10)
```

## 4. 评估脚本

### 4.1 单一数据集评估

使用以下命令评估单个数据集:

```bash
python scripts/evaluate_probabilistic.py --data ETTh1 --pred_len 96 --uncertainty_method diffusion
```

主要参数:
- `--data`: 数据集名称 (ETTh1, ETTh2, ETTm1, ETTm2, ECL, Traffic)
- `--pred_len`: 预测长度
- `--uncertainty_method`: 不确定性估计方法 (diffusion, dropout, ensemble)
- `--num_samples`: 生成样本数量
- `--pred_noise_level`: 预测噪声水平

### 4.2 批量评估

使用批量评估脚本测试所有数据集、多种预测长度和不确定性方法:

```bash
bash scripts/evaluate_all_probabilistic.sh
```

结果将保存在 `./results/prob_metrics/` 目录下。

## 5. 参数调优

### 5.1 `uncertainty_method`

- `diffusion`: 质量最高但速度最慢的方法
- `dropout`: 提供更多多样性，适用于有许多Dropout层的模型
- `ensemble`: 最快的方法，适用于快速评估

### 5.2 `num_samples`

- 推荐值: 100-500
- 增加样本数量可以提高概率指标的稳定性，但会增加计算成本

### 5.3 `pred_noise_level`

- 推荐值: 0.01-0.1
- 较大的值会产生更分散的分布，较小的值会产生更集中的分布

## 6. 实现细节

LDM4TS的概率预测功能基于NsDiff项目的实现进行扩展，但针对LDM4TS的特性进行了优化：

1. 对`LatentDiffusionModel`的采样过程进行了改进
2. 增加了多样化的不确定性估计方法
3. 优化了评估指标的计算方式

## 7. 局限性

- `diffusion`方法在大数据集上计算成本较高
- 指标计算对于高维数据可能较慢

## 8. 引用

如果您使用了LDM4TS的概率预测功能，请引用以下论文：

```
@article{LDM4TS2023,
  title={LDM4TS: Multi-View Vision Transformation and Multi-Modal Conditional-Guided Latent Diffusion for Time Series Forecasting},
  author={...},
  journal={...},
  year={2023}
}
``` 