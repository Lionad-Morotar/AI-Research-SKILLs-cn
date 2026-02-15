# Wanda：基于权重和激活的剪枝

基于 ICLR 2024 论文（arXiv 2306.11695）- A Simple and Effective Pruning Approach for Large Language Models

## 概述

**论文来源**：https://arxiv.org/abs/2306.11695
**会议**：ICLR 2024
**GitHub**：https://github.com/locuslab/wanda

Wanda 通过权重幅度 x 输入激活来剪枝大语言模型，在 50% 稀疏度下准确率损失 <1%，无需重训练。

## 核心创新

### 剪枝准则

**关键洞察**：权重重要性 = 幅度 x 使用量

```python
importance(w_ij) = |w_ij| × ||X_i||

其中：
- w_ij：连接输入 i 到输出 j 的权重
- X_i：维度 i 的输入激活范数
- ||·||：L2 范数
```

**直觉**：
- 大权重幅度 → 重要参数
- 高激活 → 频繁使用的维度
- 乘积捕获两个因素

### 与幅度剪枝的比较

**幅度剪枝**（基线）：
```python
importance = |weight|  # 仅考虑权重大小
```

**Wanda**：
```python
importance = |weight| × activation  # 也考虑使用量
```

**示例**：
```
权重 A：幅度=0.5，激活=0.1 → 重要性=0.05
权重 B：幅度=0.3，激活=0.8 → 重要性=0.24

幅度剪枝：保留 A（更大权重）
Wanda：保留 B（整体更重要）✓
```

## 算法

### 一次性剪枝

```python
import torch
from transformers import AutoModelForCausalLM

def wanda_prune(model, calib_data, sparsity=0.5):
    """
    Wanda 剪枝算法。

    步骤：
    1. 在校准数据上收集激活统计
    2. 计算重要性 = |权重| × 激活
    3. 剪枝最低重要性的权重
    4. 返回剪枝后的模型（无需重训练！）
    """

    # 步骤 1：收集激活
    activations = {}

    def activation_hook(name):
        def hook(module, input, output):
            # 存储输入激活范数
            X = input[0].detach()
            # 每个输入维度的范数
            act_norm = X.abs().mean(dim=0)  # 在批次/序列上平均
            if name in activations:
                activations[name] += act_norm
            else:
                activations[name] = act_norm
        return hook

    # 注册钩子
    hooks = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            hook = module.register_forward_hook(activation_hook(name))
            hooks.append(hook)

    # 运行校准
    model.eval()
    with torch.no_grad():
        for batch in calib_data:
            model(**batch)

    # 移除钩子
    for hook in hooks:
        hook.remove()

    # 步骤 2 和 3：基于重要性剪枝
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and name in activations:
            W = module.weight.data
            act = activations[name]

            # 计算重要性（每个输出维度）
            importance = W.abs() * act.unsqueeze(0)  # (out_features, in_features)

            # 找到稀疏度阈值
            threshold = torch.quantile(importance.flatten(), sparsity)

            # 创建掩码
            mask = importance >= threshold

            # 应用剪枝
            W.data *= mask.float()

    return model
```

### 每输出剪枝

**关键细节**：剪枝是针对每个输出维度的，而非全局。

```python
# 对于每个输出维度，剪枝 sparsity% 的权重

for out_dim in range(out_features):
    # 此输出的重要性
    importance_out = |W[out_dim, :]| × activation

    # 剪枝此输出 sparsity% 的权重
    threshold = quantile(importance_out, sparsity)
    mask_out = importance_out >= threshold

    # 应用
    W[out_dim, :] *= mask_out
```

**原因**：确保每个输出有相似容量（平衡剪枝）。

## 校准数据

### 需求

**数量**：128 个样本（来自论文）
**来源**：任何文本语料（C4、WikiText 等）
**长度**：每个样本 2048 token

```python
from datasets import load_dataset

# 加载校准数据集
calib_dataset = load_dataset("allenai/c4", "en", split="train", streaming=True)
calib_samples = []

for i, example in enumerate(calib_dataset):
    if i >= 128:
        break
    text = example['text'][:2048]  # 前 2048 个字符
    calib_samples.append(text)

# 分词
tokenized = tokenizer(
    calib_samples,
    return_tensors="pt",
    padding=True,
    truncation=True,
    max_length=2048
)
```

**质量**：更高质量的数据 → 稍好的剪枝（但不关键）。

## 性能结果

**来自 ICLR 2024 论文**（LLaMA 模型在零样本任务上）：

### 非结构化稀疏

| 模型 | 稀疏度 | 方法 | 困惑度（WikiText2） | 平均准确率 |
|------|--------|------|-------------------|-----------|
| LLaMA-7B | 0% | 基线 | 5.68 | 60.2% |
| LLaMA-7B | 50% | 幅度 | 8.45 | 55.3%（-4.9%） |
| LLaMA-7B | 50% | SparseGPT | 6.32 | 59.1%（-1.1%） |
| LLaMA-7B | 50% | **Wanda** | **6.18** | **59.4%（-0.8%）** |

**关键发现**：Wanda 用更简单的算法（无 Hessian）达到接近 SparseGPT 的质量。

### N:M 结构化稀疏（硬件友好）

| 模型 | 稀疏模式 | Wanda 困惑度 | 幅度困惑度 | 加速 |
|------|---------|-------------|-----------|------|
| LLaMA-7B | 2:4（50%） | 6.42 | 9.12 | 2.0×（A100） |
| LLaMA-7B | 4:8（50%） | 6.38 | 8.95 | 2.0×（A100） |

**N:M 稀疏**：与 NVIDIA 稀疏张量核心兼容。

### 扩展到大模型

| 模型大小 | 稀疏度 | Wanda 困惑度 | 退化 |
|---------|--------|-------------|------|
| LLaMA-7B | 50% | 6.18 | +0.50 |
| LLaMA-13B | 50% | 5.42 | +0.38 |
| LLaMA-30B | 50% | 4.77 | +0.21 |
| LLaMA-65B | 50% | 4.25 | +0.15 |

**扩展行为**：更大的模型 → 更好的剪枝（更多冗余）。

## 扩展

### 带N:M稀疏的Wanda

```python
def wanda_nm_prune(model, calib_data, n=2, m=4):
    """
    带 N:M 结构化稀疏的 Wanda。

    每 M 个连续权重中保留前 N 个。
    与 NVIDIA 稀疏张量核心兼容。
    """
    # 收集激活（与标准 Wanda 相同）
    activations = collect_activations(model, calib_data)

    # 使用 N:M 模式剪枝
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            W = module.weight.data
            act = activations[name]

            # 重要性
            importance = W.abs() * act.unsqueeze(0)

            # 应用 N:M 剪枝
            W.data = apply_nm_mask(W, importance, n=n, m=m)

    return model

def apply_nm_mask(weight, importance, n=2, m=4):
    """应用 N:M 稀疏模式。"""
    shape = weight.shape

    # 展平并填充到 M 的倍数
    importance_flat = importance.flatten()
    weight_flat = weight.flatten()

    pad_size = (m - len(importance_flat) % m) % m
    importance_padded = F.pad(importance_flat, (0, pad_size))
    weight_padded = F.pad(weight_flat, (0, pad_size))

    # 重塑为 M 的组
    importance_grouped = importance_padded.reshape(-1, m)
    weight_grouped = weight_padded.reshape(-1, m)

    # 找到每组的前 N 个
    _, indices = torch.topk(importance_grouped, n, dim=-1)

    # 创建掩码
    mask = torch.zeros_like(importance_grouped)
    mask.scatter_(1, indices, 1.0)

    # 应用
    weight_pruned = weight_grouped * mask
    weight_pruned = weight_pruned.flatten()[:len(weight_flat)]

    return weight_pruned.reshape(shape)
```

## 与 SparseGPT 的比较

| 方面 | Wanda | SparseGPT |
|------|-------|-----------|
| **复杂度** | 每层 O(n) | 每层 O(n²)（Hessian） |
| **速度** | 快（~分钟） | 慢（~小时） |
| **内存** | 低（激活） | 高（Hessian 矩阵） |
| **质量（50%）** | -0.8% 准确率 | -0.4% 准确率 |
| **实现** | 简单（~100 行） | 复杂（矩阵求逆） |

**权衡**：
- Wanda：更简单、更快、质量稍低
- SparseGPT：更复杂、更慢、质量稍高

**建议**：除非需要绝对最佳质量，否则使用 Wanda。

## 实际部署

### 完整剪枝脚本

```bash
# 克隆 Wanda 仓库
git clone https://github.com/locuslab/wanda
cd wanda

# 安装依赖
pip install torch transformers datasets

# 将 LLaMA-7B 剪枝到 50% 稀疏度
python main.py \
    --model meta-llama/Llama-2-7b-hf \
    --prune_method wanda \
    --sparsity_ratio 0.5 \
    --sparsity_type unstructured \
    --save ./pruned_models/llama-7b-wanda-50

# 使用 2:4 结构化稀疏剪枝（NVIDIA GPU）
python main.py \
    --model meta-llama/Llama-2-7b-hf \
    --prune_method wanda \
    --sparsity_ratio 0.5 \
    --sparsity_type 2:4 \
    --save ./pruned_models/llama-7b-wanda-2-4
```

### 评估

```python
from lm_eval import evaluator

# 评估剪枝模型
results = evaluator.simple_evaluate(
    model="hf",
    model_args="pretrained=./pruned_models/llama-7b-wanda-50",
    tasks=["arc_easy", "arc_challenge", "hellaswag", "winogrande"],
    batch_size=8
)

print("50% 剪枝后的准确率：")
for task, score in results['results'].items():
    print(f"{task}: {score['acc']:.3f}")
```

## 局限性

1. **无重训练**：仅一次性（无法从不良剪枝中恢复）
2. **激活依赖**：需要校准数据
3. **非结构化稀疏**：无专用硬件无加速（除非使用 N:M）

## 资源

- **论文**：https://arxiv.org/abs/2306.11695
- **GitHub**：https://github.com/locuslab/wanda
- **ICLR 2024**：https://openreview.net/forum?id=PxoFut3dWW
