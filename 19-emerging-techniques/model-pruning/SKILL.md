---
name: model-pruning
description: 使用 Wanda 和 SparseGPT 等剪枝技术减少大语言模型大小并加速推理。适用于在无需重新训练的情况下压缩模型，实现 50% 稀疏度且精度损失极小，或在硬件加速器上实现更快的推理。涵盖非结构化剪枝、结构化剪枝、N:M 稀疏、幅值剪枝和一次性方法。
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [Emerging Techniques, Model Pruning, Wanda, SparseGPT, Sparsity, Model Compression, N:M Sparsity, One-Shot Pruning, Structured Pruning, Unstructured Pruning, Fast Inference]
dependencies: [transformers, torch]
---

# 模型剪枝：压缩大语言模型

## 何时使用此 Skill

当你需要以下场景时使用模型剪枝：
- **减少模型大小** 40-60%，精度损失 <1%
- **加速推理** 使用硬件友好的稀疏性（2-4 倍加速）
- **在受限硬件上部署**（移动设备、边缘设备）
- **无需重新训练压缩** 使用一次性方法
- **实现高效服务** 减少内存占用

**核心技术**：Wanda（权重 × 激活）、SparseGPT（二阶）、结构化剪枝、N:M 稀疏

**论文**：Wanda ICLR 2024 (arXiv 2306.11695)、SparseGPT (arXiv 2301.00774)

## 安装

```bash
# Wanda 实现
git clone https://github.com/locuslab/wanda
cd wanda
pip install -r requirements.txt

# 可选：SparseGPT
git clone https://github.com/IST-DASLab/sparsegpt
cd sparsegpt
pip install -e .

# 依赖
pip install torch transformers accelerate
```

## 快速开始

### Wanda 剪枝（一次性，无需重新训练）

**来源**：ICLR 2024 (arXiv 2306.11695)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 加载模型
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    torch_dtype=torch.float16,
    device_map="cuda"
)
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")

# 校准数据（用于激活统计的小数据集）
calib_data = [
    "The quick brown fox jumps over the lazy dog.",
    "Machine learning is transforming the world.",
    "Artificial intelligence powers modern applications.",
]

# Wanda 剪枝函数
def wanda_prune(model, calib_data, sparsity=0.5):
    """
    Wanda：通过权重幅值 × 输入激活进行剪枝。

    Args:
        sparsity: 要剪枝的权重比例（0.5 = 50%）
    """
    # 1. 收集激活统计信息
    activations = {}

    def hook_fn(name):
        def hook(module, input, output):
            # 存储输入激活范数
            activations[name] = input[0].detach().abs().mean(dim=0)
        return hook

    # 为所有线性层注册钩子
    hooks = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            hooks.append(module.register_forward_hook(hook_fn(name)))

    # 运行校准数据
    model.eval()
    with torch.no_grad():
        for text in calib_data:
            inputs = tokenizer(text, return_tensors="pt").to(model.device)
            model(**inputs)

    # 移除钩子
    for hook in hooks:
        hook.remove()

    # 2. 基于 |weight| × activation 剪枝权重
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and name in activations:
            W = module.weight.data
            act = activations[name]

            # 计算重要性：|weight| × activation
            importance = W.abs() * act.unsqueeze(0)

            # 展平并找到阈值
            threshold = torch.quantile(importance.flatten(), sparsity)

            # 创建掩码
            mask = importance >= threshold

            # 应用掩码（剪枝）
            W *= mask.float()

    return model

# 应用 Wanda 剪枝（50% 稀疏度，一次性，无需重新训练）
pruned_model = wanda_prune(model, calib_data, sparsity=0.5)

# 保存
pruned_model.save_pretrained("./llama-2-7b-wanda-50")
```

### SparseGPT（二阶剪枝）

**来源**：arXiv 2301.00774

```python
from sparsegpt import SparseGPT

# 加载模型
model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-2-7b-hf")

# 初始化 SparseGPT
pruner = SparseGPT(model)

# 校准数据
calib_data = load_calibration_data()  # ~128 个样本

# 剪枝（一次性，逐层重建）
pruned_model = pruner.prune(
    calib_data=calib_data,
    sparsity=0.5,           # 50% 稀疏度
    prunen=0,               # 非结构化 (0) 或 N:M 结构化
    prunem=0,
    percdamp=0.01,          # Hessian 逆的阻尼
)

# 结果：50% 稀疏度下几乎无损剪枝
```

### N:M 结构化剪枝（硬件加速器）

```python
def nm_prune(weight, n=2, m=4):
    """
    N:M 剪枝：在 M 个连续权重中保留 N 个权重。
    例如：2:4 = 每 4 个权重中保留 2 个。

    兼容 NVIDIA 稀疏张量核心（2:4, 4:8）。
    """
    # 将权重重塑为 M 的一组
    shape = weight.shape
    weight_flat = weight.flatten()

    # 填充到 M 的倍数
    pad_size = (m - weight_flat.numel() % m) % m
    weight_padded = F.pad(weight_flat, (0, pad_size))

    # 重塑为 (num_groups, m)
    weight_grouped = weight_padded.reshape(-1, m)

    # 在每组中找到前 N 个
    _, indices = torch.topk(weight_grouped.abs(), n, dim=-1)

    # 创建掩码
    mask = torch.zeros_like(weight_grouped)
    mask.scatter_(1, indices, 1.0)

    # 应用掩码
    weight_pruned = weight_grouped * mask

    # 重塑回原形状
    weight_pruned = weight_pruned.flatten()[:weight_flat.numel()]
    return weight_pruned.reshape(shape)

# 应用 2:4 稀疏度（NVIDIA 硬件）
for name, module in model.named_modules():
    if isinstance(module, torch.nn.Linear):
        module.weight.data = nm_prune(module.weight.data, n=2, m=4)

# 50% 稀疏度，在 A100 上使用稀疏张量核心可获得 2 倍加速
```

## 核心概念

### 1. 剪枝标准

**幅值剪枝**（基线）：
```python
# 剪枝绝对值最小的权重
importance = weight.abs()
threshold = torch.quantile(importance, sparsity)
mask = importance >= threshold
```

**Wanda**（权重 × 激活）：
```python
# 重要性 = |weight| × input_activation
importance = weight.abs() * activation
# 比单纯幅值更好（考虑了使用情况）
```

**SparseGPT**（二阶）：
```python
# 使用 Hessian（二阶导数）计算重要性
# 更准确但计算量大
importance = weight^2 / diag(Hessian)
```

### 2. 结构化 vs 非结构化

**非结构化**（细粒度）：
- 剪枝单个权重
- 更高质量（更好的精度）
- 无硬件加速（不规则稀疏）

**结构化**（粗粒度）：
- 剪枝整个神经元、头或层
- 较低质量（更多精度损失）
- 硬件加速（规则稀疏）

**半结构化（N:M）**：
- 两全其美
- 50% 稀疏度（2:4）→ NVIDIA GPU 上 2 倍加速
- 最小的精度损失

### 3. 稀疏模式

```python
# 非结构化（随机）
# [1, 0, 1, 0, 1, 1, 0, 0]
# 优点：灵活，高质量
# 缺点：无加速

# 结构化（块）
# [1, 1, 0, 0, 1, 1, 0, 0]
# 优点：硬件友好
# 缺点：更多精度损失

# N:M（半结构化）
# [1, 0, 1, 0] [1, 1, 0, 0]  (2:4 模式)
# 优点：硬件加速 + 良好质量
# 缺点：需要特定硬件（NVIDIA）
```

## 剪枝策略

### 策略 1：渐进式幅值剪枝

```python
def gradual_prune(model, initial_sparsity=0.0, final_sparsity=0.5, num_steps=100):
    """在训练过程中逐渐增加稀疏度。"""
    for step in range(num_steps):
        # 当前稀疏度
        current_sparsity = initial_sparsity + (final_sparsity - initial_sparsity) * (step / num_steps)

        # 以当前稀疏度剪枝
        for module in model.modules():
            if isinstance(module, torch.nn.Linear):
                weight = module.weight.data
                threshold = torch.quantile(weight.abs().flatten(), current_sparsity)
                mask = weight.abs() >= threshold
                weight *= mask.float()

        # 训练一步
        train_step(model)

    return model
```

### 策略 2：逐层剪枝

```python
def layer_wise_prune(model, sparsity_per_layer):
    """不同层使用不同的稀疏度。"""
    # 早期层：较少剪枝（更重要）
    # 后期层：较多剪枝（较不关键）

    sparsity_schedule = {
        "layer.0": 0.3,   # 30% 稀疏度
        "layer.1": 0.4,
        "layer.2": 0.5,
        "layer.3": 0.6,   # 60% 稀疏度
    }

    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            # 查找层索引
            for layer_name, sparsity in sparsity_schedule.items():
                if layer_name in name:
                    # 以特定层稀疏度剪枝
                    prune_layer(module, sparsity)
                    break

    return model
```

### 策略 3：迭代剪枝 + 微调

```python
def iterative_prune_finetune(model, target_sparsity=0.5, iterations=5):
    """逐渐剪枝并在迭代之间进行微调。"""
    current_sparsity = 0.0
    sparsity_increment = target_sparsity / iterations

    for i in range(iterations):
        # 增加稀疏度
        current_sparsity += sparsity_increment

        # 剪枝
        prune_model(model, sparsity=current_sparsity)

        # 微调（恢复精度）
        fine_tune(model, epochs=2, lr=1e-5)

    return model

# 结果：在高稀疏度下比一次性方法精度更好
```

## 生产部署

### 完整剪枝流水线

```python
from transformers import Trainer, TrainingArguments

def production_pruning_pipeline(
    model_name="meta-llama/Llama-2-7b-hf",
    target_sparsity=0.5,
    method="wanda",  # 或 "sparsegpt"
):
    # 1. 加载模型
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # 2. 加载校准数据
    calib_dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train[:1000]")

    # 3. 应用剪枝
    if method == "wanda":
        pruned_model = wanda_prune(model, calib_dataset, sparsity=target_sparsity)
    elif method == "sparsegpt":
        pruner = SparseGPT(model)
        pruned_model = pruner.prune(calib_dataset, sparsity=target_sparsity)

    # 4.（可选）微调以恢复精度
    training_args = TrainingArguments(
        output_dir="./pruned-model",
        num_train_epochs=1,
        per_device_train_batch_size=4,
        learning_rate=1e-5,
        bf16=True,
    )

    trainer = Trainer(
        model=pruned_model,
        args=training_args,
        train_dataset=finetune_dataset,
    )

    trainer.train()

    # 5. 保存
    pruned_model.save_pretrained("./pruned-llama-7b-50")
    tokenizer.save_pretrained("./pruned-llama-7b-50")

    return pruned_model

# 使用
pruned_model = production_pruning_pipeline(
    model_name="meta-llama/Llama-2-7b-hf",
    target_sparsity=0.5,
    method="wanda"
)
```

### 评估

```python
from lm_eval import evaluator

# 评估剪枝后与原始模型
original_results = evaluator.simple_evaluate(
    model="hf",
    model_args="pretrained=meta-llama/Llama-2-7b-hf",
    tasks=["arc_easy", "hellaswag", "winogrande"],
)

pruned_results = evaluator.simple_evaluate(
    model="hf",
    model_args="pretrained=./pruned-llama-7b-50",
    tasks=["arc_easy", "hellaswag", "winogrande"],
)

# 比较
print(f"原始: {original_results['results']['arc_easy']['acc']:.3f}")
print(f"剪枝后:   {pruned_results['results']['arc_easy']['acc']:.3f}")
print(f"精度下降: {(original_results - pruned_results):.3f}")

# 50% 稀疏度下的典型结果：
# - Wanda: <1% 精度损失
# - SparseGPT: <0.5% 精度损失
# - 幅值: 2-3% 精度损失
```

## 最佳实践

### 1. 稀疏度选择

```python
# 保守（安全）
sparsity = 0.3  # 30%, <0.5% 损失

# 平衡（推荐）
sparsity = 0.5  # 50%, ~1% 损失

# 激进（有风险）
sparsity = 0.7  # 70%, 2-5% 损失

# 极端（依赖模型）
sparsity = 0.9  # 90%, 显著下降
```

### 2. 方法选择

```python
# 一次性，无需重新训练 → Wanda 或 SparseGPT
if no_retraining_budget:
    use_method = "wanda"  # 更快

# 最佳质量 → SparseGPT
if need_best_quality:
    use_method = "sparsegpt"  # 更准确

# 硬件加速 → N:M 结构化
if need_speedup:
    use_method = "nm_prune"  # 2:4 或 4:8
```

### 3. 避免常见陷阱

```python
# ❌ 错误：没有校准数据就剪枝
prune_random(model)  # 没有激活统计信息

# ✅ 正确：使用校准数据
prune_wanda(model, calib_data)

# ❌ 错误：一次性稀疏度过高
prune(model, sparsity=0.9)  # 大量精度损失

# ✅ 正确：渐进式或迭代式
iterative_prune(model, target=0.9, steps=10)
```

## 性能比较

**50% 稀疏度下的剪枝方法**（LLaMA-7B）：

| 方法 | 精度损失 | 速度 | 内存 | 是否需要重新训练 |
|------|----------|------|------|------------------|
| **幅值** | -2.5% | 1.0× | -50% | 否 |
| **Wanda** | -0.8% | 1.0× | -50% | 否 |
| **SparseGPT** | -0.4% | 1.0× | -50% | 否 |
| **N:M (2:4)** | -1.0% | 2.0× | -50% | 否 |
| **结构化** | -3.0% | 2.0× | -50% | 否 |

**来源**：Wanda 论文 (ICLR 2024)、SparseGPT 论文

## 资源

- **Wanda 论文 (ICLR 2024)**：https://arxiv.org/abs/2306.11695
- **Wanda GitHub**：https://github.com/locuslab/wanda
- **SparseGPT 论文**：https://arxiv.org/abs/2301.00774
- **SparseGPT GitHub**：https://github.com/IST-DASLab/sparsegpt
- **NVIDIA 稀疏张量核心**：https://developer.nvidia.com/blog/accelerating-inference-with-sparsity-using-ampere-and-tensorrt/


