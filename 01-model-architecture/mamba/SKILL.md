---
name: mamba-architecture
description: 状态空间模型，复杂度 O(n)，对比 Transformer 的 O(n²)。推理速度提升 5 倍，支持百万级 token 序列，无需 KV 缓存。选择性 SSM 采用硬件感知设计。Mamba-1 (d_state=16) 和 Mamba-2 (d_state=128, 多头架构)。HuggingFace 上有 130M-2.8B 参数的模型。
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [Model Architecture, Mamba, State Space Models, SSM, Linear Complexity, Long Context, Efficient Inference, Hardware-Aware, Alternative To Transformers]
dependencies: [mamba-ssm, torch, transformers, causal-conv1d]
---

# Mamba - 选择性状态空间模型

## 快速开始

Mamba 是一种状态空间模型架构，在序列建模中实现 O(n) 线性复杂度。

**安装**:
```bash
# 安装 causal-conv1d（可选，用于提升效率）
pip install causal-conv1d>=1.4.0

# 安装 Mamba
pip install mamba-ssm
# 或同时安装两者
pip install mamba-ssm[causal-conv1d]
```

**前置条件**: Linux, NVIDIA GPU, PyTorch 1.12+, CUDA 11.6+

**基本用法**（Mamba 块）:
```python
import torch
from mamba_ssm import Mamba

batch, length, dim = 2, 64, 16
x = torch.randn(batch, length, dim).to("cuda")

model = Mamba(
    d_model=dim,      # 模型维度
    d_state=16,       # SSM 状态维度
    d_conv=4,         # Conv1d 卷积核大小
    expand=2          # 扩展因子
).to("cuda")

y = model(x)  # O(n) 复杂度！
assert y.shape == x.shape
```

## 常用工作流

### 工作流 1: 使用 Mamba-2 构建语言模型

**完整的语言模型与生成**:
```python
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
from mamba_ssm.models.config_mamba import MambaConfig
import torch

# 配置 Mamba-2 语言模型
config = MambaConfig(
    d_model=1024,           # 隐藏维度
    n_layer=24,             # 层数
    vocab_size=50277,       # 词表大小
    ssm_cfg=dict(
        layer="Mamba2",     # 使用 Mamba-2
        d_state=128,        # Mamba-2 使用更大的状态
        headdim=64,         # 头维度
        ngroups=1           # 分组数
    )
)

model = MambaLMHeadModel(config, device="cuda", dtype=torch.float16)

# 生成文本
input_ids = torch.randint(0, 1000, (1, 20), device="cuda", dtype=torch.long)
output = model.generate(
    input_ids=input_ids,
    max_length=100,
    temperature=0.7,
    top_p=0.9
)
```

### 工作流 2: 使用预训练 Mamba 模型

**从 HuggingFace 加载**:
```python
from transformers import AutoTokenizer
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel

# 加载预训练模型
model_name = "state-spaces/mamba-2.8b"
tokenizer = AutoTokenizer.from_pretrained("EleutherAI/gpt-neox-20b")  # 使用兼容的 tokenizer
model = MambaLMHeadModel.from_pretrained(model_name, device="cuda", dtype=torch.float16)

# 生成
prompt = "The future of AI is"
input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to("cuda")
output_ids = model.generate(
    input_ids=input_ids,
    max_length=200,
    temperature=0.7,
    top_p=0.9,
    repetition_penalty=1.2
)
generated_text = tokenizer.decode(output_ids[0])
print(generated_text)
```

**可用模型**:
- `state-spaces/mamba-130m`
- `state-spaces/mamba-370m`
- `state-spaces/mamba-790m`
- `state-spaces/mamba-1.4b`
- `state-spaces/mamba-2.8b`

### 工作流 3: Mamba-1 vs Mamba-2

**Mamba-1**（较小的状态）:
```python
from mamba_ssm import Mamba

model = Mamba(
    d_model=256,
    d_state=16,      # 较小的状态维度
    d_conv=4,
    expand=2
).to("cuda")
```

**Mamba-2**（多头架构，更大的状态）:
```python
from mamba_ssm import Mamba2

model = Mamba2(
    d_model=256,
    d_state=128,     # 更大的状态维度
    d_conv=4,
    expand=2,
    headdim=64,      # 多头的头维度
    ngroups=1        # 并行分组
).to("cuda")
```

**主要区别**:
- **状态大小**: Mamba-1 (d_state=16) vs Mamba-2 (d_state=128)
- **架构**: Mamba-2 采用多头结构
- **归一化**: Mamba-2 使用 RMSNorm
- **分布式**: Mamba-2 支持张量并行

### 工作流 4: 与 Transformer 的基准对比

**生成速度对比**:
```bash
# 基准测试 Mamba
python benchmarks/benchmark_generation_mamba_simple.py \
  --model-name "state-spaces/mamba-2.8b" \
  --prompt "The future of machine learning is" \
  --topp 0.9 --temperature 0.7 --repetition-penalty 1.2

# 基准测试 Transformer
python benchmarks/benchmark_generation_mamba_simple.py \
  --model-name "EleutherAI/pythia-2.8b" \
  --prompt "The future of machine learning is" \
  --topp 0.9 --temperature 0.7 --repetition-penalty 1.2
```

**预期结果**:
- **Mamba**: 推理速度快 5 倍
- **内存**: 无需 KV 缓存
- **扩展性**: 随序列长度线性增长

## 何时使用 vs 替代方案

**使用 Mamba 的场景**:
- 需要处理长序列（100K+ tokens）
- 需要比 Transformer 更快的推理速度
- 内存受限（无需 KV 缓存）
- 构建流式应用
- 线性扩展很重要

**优势**:
- **O(n) 复杂度**: 线性 vs 二次方
- **5 倍推理加速**: 无注意力开销
- **无需 KV 缓存**: 更低的内存占用
- **百万级 token 序列**: 硬件高效
- **流式处理**: 每个 token 恒定内存

**替代方案**:
- **Transformers**: 需要最佳性能，计算资源充足
- **RWKV**: 需要 RNN+Transformer 混合架构
- **RetNet**: 需要基于保留的架构
- **Hyena**: 需要基于卷积的方法

## 常见问题

**问题: CUDA 内存不足**

减少批次大小或使用梯度检查点:
```python
model = MambaLMHeadModel(config, device="cuda", dtype=torch.float16)
model.gradient_checkpointing_enable()  # 启用检查点
```

**问题: 安装缓慢**

安装二进制包（而非从源码编译）:
```bash
pip install mamba-ssm --no-build-isolation
```

**问题: 缺少 causal-conv1d**

单独安装:
```bash
pip install causal-conv1d>=1.4.0
```

**问题: 无法从 HuggingFace 加载模型**

使用 `MambaLMHeadModel.from_pretrained`（而非 `AutoModel`）:
```python
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
model = MambaLMHeadModel.from_pretrained("state-spaces/mamba-2.8b")
```

## 进阶主题

**选择性 SSM**: 参见 [references/selective-ssm.md](references/selective-ssm.md) 了解数学公式、状态空间方程，以及选择性如何实现 O(n) 复杂度。

**Mamba-2 架构**: 参见 [references/mamba2-details.md](references/mamba2-details.md) 了解多头结构、张量并行和分布式训练配置。

**性能优化**: 参见 [references/performance.md](references/performance.md) 了解硬件感知设计、CUDA 内核和内存效率技术。

## 硬件要求

- **GPU**: 支持 CUDA 11.6+ 的 NVIDIA 显卡
- **显存**:
  - 130M 模型: 2GB
  - 370M 模型: 4GB
  - 790M 模型: 8GB
  - 1.4B 模型: 14GB
  - 2.8B 模型: 28GB (FP16)
- **推理**: 比 Transformer 快 5 倍
- **内存**: 无 KV 缓存（低于 Transformer）

**性能**（对比 Transformer）:
- **速度**: 推理快 5 倍
- **内存**: 减少 50%（无 KV 缓存）
- **扩展性**: 线性 vs 二次方

## 资源

- 论文 (Mamba-1): https://arxiv.org/abs/2312.00752 (2023年12月)
- 论文 (Mamba-2): https://arxiv.org/abs/2405.21060 (2024年5月)
- GitHub: https://github.com/state-spaces/mamba ⭐ 13,000+
- 模型: https://huggingface.co/state-spaces
- 文档: 仓库 README 和 wiki


