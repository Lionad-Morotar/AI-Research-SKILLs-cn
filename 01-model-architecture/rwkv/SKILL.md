---
name: rwkv-architecture
description: RNN+Transformer 混合架构，推理复杂度 O(n)。线性时间，无限上下文，无需 KV 缓存。像 GPT 一样训练（并行），像 RNN 一样推理（序列）。Linux Foundation AI 项目。已在 Windows、Office、NeMo 中投产。RWKV-7（2025年3月）。模型参数量最高 14B。
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [RWKV, Model Architecture, RNN, Transformer Hybrid, Linear Complexity, Infinite Context, Efficient Inference, Linux Foundation, Alternative Architecture]
dependencies: [rwkv, torch, transformers]
---

# RWKV - Receptance Weighted Key Value

## 快速开始

RWKV (RwaKuv) 结合了 Transformer 的并行化（训练）与 RNN 的效率（推理）。

**安装**:
```bash
# 安装 PyTorch
pip install torch --upgrade --extra-index-url https://download.pytorch.org/whl/cu121

# 安装依赖
pip install pytorch-lightning==1.9.5 deepspeed wandb ninja --upgrade

# 安装 RWKV
pip install rwkv
```

**基本用法**（GPT 模式 + RNN 模式）:
```python
import os
from rwkv.model import RWKV

os.environ["RWKV_JIT_ON"] = '1'
os.environ["RWKV_CUDA_ON"] = '1'  # 使用 CUDA 内核加速

# 加载模型
model = RWKV(
    model='/path/to/RWKV-4-Pile-1B5-20220903-8040',
    strategy='cuda fp16'
)

# GPT 模式（并行处理）
out, state = model.forward([187, 510, 1563, 310, 247], None)
print(out.detach().cpu().numpy())  # Logits

# RNN 模式（序列处理，结果相同）
out, state = model.forward([187, 510], None)  # 前 2 个 token
out, state = model.forward([1563], state)      # 下一个 token
out, state = model.forward([310, 247], state)  # 最后的 token
print(out.detach().cpu().numpy())  # 与上面的 logits 相同！
```

## 常见工作流

### 工作流 1: 文本生成（流式）

**高效的逐 token 生成**:
```python
from rwkv.model import RWKV
from rwkv.utils import PIPELINE

model = RWKV(model='RWKV-4-Pile-14B-20230313-ctx8192-test1050', strategy='cuda fp16')
pipeline = PIPELINE(model, "20B_tokenizer.json")

# 初始提示词
prompt = "The future of AI is"
state = None

# 逐 token 处理提示词
for token in prompt:
    out, state = pipeline.model.forward(pipeline.encode(token), state)

# 继续生成
for _ in range(100):
    out, state = pipeline.model.forward(None, state)
    token = pipeline.sample_logits(out)
    print(pipeline.decode(token), end='', flush=True)
```

**核心优势**: 每 token 恒定内存（无需增长的 KV 缓存）

### 工作流 2: 长上下文处理（无限上下文）

**处理百万 token 序列**:
```python
model = RWKV(model='RWKV-4-Pile-14B', strategy='cuda fp16')

# 处理超长文档
state = None
long_document = load_document()  # 例如：1M 个 token

# 流式处理整个文档
for chunk in chunks(long_document, chunk_size=1024):
    out, state = model.forward(chunk, state)

# state 现在包含整个 1M token 文档的信息
# 内存使用：O(1)（恒定，而非 O(n)！）
```

### 工作流 3: 微调 RWKV

**标准微调工作流**:
```python
# 训练脚本
import pytorch_lightning as pl
from rwkv.model import RWKV
from rwkv.trainer import RWKVTrainer

# 配置模型
config = {
    'n_layer': 24,
    'n_embd': 1024,
    'vocab_size': 50277,
    'ctx_len': 1024
}

# 设置训练器
trainer = pl.Trainer(
    accelerator='gpu',
    devices=8,
    precision='bf16',
    strategy='deepspeed_stage_2',
    max_epochs=1
)

# 训练
model = RWKV(config)
trainer.fit(model, train_dataloader)
```

### 工作流 4: RWKV 与 Transformer 对比

**内存对比**（1M token 序列）:
```python
# Transformer (GPT)
# 内存：注意力机制 O(n²)
# KV 缓存：1M × hidden_dim × n_layers × 2 (keys + values)
# 示例：1M × 4096 × 24 × 2 = ~400GB（不切实际！）

# RWKV
# 内存：每 token O(1)
# 状态：hidden_dim × n_layers = 4096 × 24 = ~400KB
# 效率提升 1,000,000 倍！
```

**速度对比**（推理）:
```python
# Transformer：每 token O(n)（整体二次复杂度）
# 第 1 个 token：1 次计算
# 第 2 个 token：2 次计算
# ...
# 第 1000 个 token：1000 次计算

# RWKV：每 token O(1)（整体线性复杂度）
# 每个 token：1 次计算
# 第 1000 个 token：1 次计算（与第一个相同！）
```

## 何时使用 vs 替代方案

**使用 RWKV 的场景**:
- 需要超长上下文（100K+ tokens）
- 需要恒定内存使用
- 构建流式应用
- 需要 RNN 效率同时保持 Transformer 性能
- 内存受限的部署环境

**核心优势**:
- **线性时间**: O(n) vs Transformer 的 O(n²)
- **无 KV 缓存**: 每 token 恒定内存
- **无限上下文**: 无固定窗口限制
- **可并行训练**: 像 GPT 一样
- **序列推理**: 像 RNN 一样

**替代方案**:
- **Transformers**: 需要绝对最佳性能，有充足算力
- **Mamba**: 想要状态空间模型
- **RetNet**: 需要 retention 机制
- **Hyena**: 想要基于卷积的方法

## 常见问题

**问题: 训练时内存不足**

使用梯度检查点和 DeepSpeed:
```python
trainer = pl.Trainer(
    strategy='deepspeed_stage_3',  # 完整 ZeRO-3
    precision='bf16'
)
```

**问题: 推理速度慢**

启用 CUDA 内核:
```python
os.environ["RWKV_CUDA_ON"] = '1'
```

**问题: 模型无法加载**

检查模型路径和策略:
```python
model = RWKV(
    model='/absolute/path/to/model.pth',
    strategy='cuda fp16'  # 或 'cpu fp32' 用于 CPU
)
```

**问题: RNN 模式下的状态管理**

始终在 forward 调用之间传递状态:
```python
# 错误：状态丢失
out1, _ = model.forward(tokens1, None)
out2, _ = model.forward(tokens2, None)  # 没有 tokens1 的上下文！

# 正确：状态保留
out1, state = model.forward(tokens1, None)
out2, state = model.forward(tokens2, state)  # 包含 tokens1 的上下文
```

## 进阶主题

**时间混合与通道混合**: 详见 [references/architecture-details.md](references/architecture-details.md) 了解 WKV 运算、时间衰减机制和 receptance 门控。

**状态管理**: 详见 [references/state-management.md](references/state-management.md) 了解 att_x_prev、att_kv、ffn_x_prev 状态和数值稳定性考量。

**RWKV-7 改进**: 详见 [references/rwkv7.md](references/rwkv7.md) 了解最新架构改进（2025年3月）和多模态能力。

## 硬件要求

- **GPU**: NVIDIA (CUDA 11.6+) 或 CPU
- **VRAM** (FP16):
  - 169M 模型: 1GB
  - 430M 模型: 2GB
  - 1.5B 模型: 4GB
  - 3B 模型: 8GB
  - 7B 模型: 16GB
  - 14B 模型: 32GB
- **推理**: 每 token O(1) 内存
- **训练**: 可像 GPT 一样并行化

**性能**（vs Transformers）:
- **速度**: 训练相当，推理更快
- **内存**: 长序列下减少 1000 倍
- **扩展性**: 线性 vs 二次

## 资源

- 论文 (RWKV): https://arxiv.org/abs/2305.13048 (2023年5月)
- 论文 (RWKV-7): https://arxiv.org/abs/2503.14456 (2025年3月)
- GitHub: https://github.com/BlinkDL/RWKV-LM ⭐ 12,000+
- 文档: https://wiki.rwkv.com/
- 模型: https://huggingface.co/BlinkDL
- Linux Foundation AI: 官方项目
- 生产应用: Microsoft Windows、Office 集成、NeMo 支持


