---
name: nanogpt
description: 约 300 行代码的教育性 GPT 实现。在 OpenWebText 上复现 GPT-2 (124M)。简洁、易于修改的代码，适合学习 Transformer。由 Andrej Karpathy 开发。非常适合从零开始理解 GPT 架构。可在莎士比亚数据集上训练（CPU）或在 OpenWebText 上训练（多 GPU）。
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [Model Architecture, NanoGPT, GPT-2, Educational, Andrej Karpathy, Transformer, Minimalist, From Scratch, Training]
dependencies: [torch, transformers, datasets, tiktoken, wandb]
---

# nanoGPT - 极简 GPT 训练

## 快速开始

nanoGPT 是一个简化的 GPT 实现，专为学习和实验而设计。

**安装**:
```bash
pip install torch numpy transformers datasets tiktoken wandb tqdm
```

**在莎士比亚数据集上训练**（支持 CPU）:
```bash
# 准备数据
python data/shakespeare_char/prepare.py

# 训练（CPU 上约 5 分钟）
python train.py config/train_shakespeare_char.py

# 生成文本
python sample.py --out_dir=out-shakespeare-char
```

**输出示例**:
```
ROMEO:
What say'st thou? Shall I speak, and be a man?

JULIET:
I am afeard, and yet I'll speak; for thou art
One that hath been a man, and yet I know not
What thou art.
```

## 常用工作流

### 工作流 1：字符级莎士比亚

**完整训练流程**:
```bash
# 步骤 1：准备数据（创建 train.bin, val.bin）
python data/shakespeare_char/prepare.py

# 步骤 2：训练小模型
python train.py config/train_shakespeare_char.py

# 步骤 3：生成文本
python sample.py --out_dir=out-shakespeare-char
```

**配置** (`config/train_shakespeare_char.py`):
```python
# 模型配置
n_layer = 6          # 6 个 transformer 层
n_head = 6           # 6 个注意力头
n_embd = 384         # 384 维嵌入
block_size = 256     # 256 字符上下文

# 训练配置
batch_size = 64
learning_rate = 1e-3
max_iters = 5000
eval_interval = 500

# 硬件
device = 'cpu'  # 或 'cuda'
compile = False # PyTorch 2.0 设为 True
```

**训练时间**: 约 5 分钟（CPU），约 1 分钟（GPU）

### 工作流 2：复现 GPT-2 (124M)

**在 OpenWebText 上进行多 GPU 训练**:
```bash
# 步骤 1：准备 OpenWebText（约需 1 小时）
python data/openwebtext/prepare.py

# 步骤 2：使用 DDP 训练 GPT-2 124M（8 GPU）
torchrun --standalone --nproc_per_node=8 \
  train.py config/train_gpt2.py

# 步骤 3：从训练好的模型采样
python sample.py --out_dir=out
```

**配置** (`config/train_gpt2.py`):
```python
# GPT-2 (124M) 架构
n_layer = 12
n_head = 12
n_embd = 768
block_size = 1024
dropout = 0.0

# 训练
batch_size = 12
gradient_accumulation_steps = 5 * 8  # 总 batch 约 0.5M tokens
learning_rate = 6e-4
max_iters = 600000
lr_decay_iters = 600000

# 系统
compile = True  # PyTorch 2.0
```

**训练时间**: 约 4 天（8× A100）

### 工作流 3：微调预训练 GPT-2

**从 OpenAI 检查点开始**:
```python
# 在 train.py 或配置文件中
init_from = 'gpt2'  # 选项: gpt2, gpt2-medium, gpt2-large, gpt2-xl

# 模型自动加载 OpenAI 权重
python train.py config/finetune_shakespeare.py
```

**示例配置** (`config/finetune_shakespeare.py`):
```python
# 从 GPT-2 开始
init_from = 'gpt2'

# 数据集
dataset = 'shakespeare_char'
batch_size = 1
block_size = 1024

# 微调
learning_rate = 3e-5  # 微调时使用较低学习率
max_iters = 2000
warmup_iters = 100

# 正则化
weight_decay = 1e-1
```

### 工作流 4：自定义数据集

**在自己的文本上训练**:
```python
# data/custom/prepare.py
import numpy as np

# 加载你的数据
with open('my_data.txt', 'r') as f:
    text = f.read()

# 创建字符映射
chars = sorted(list(set(text)))
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

# 分词
data = np.array([stoi[ch] for ch in text], dtype=np.uint16)

# 划分训练集/验证集
n = len(data)
train_data = data[:int(n*0.9)]
val_data = data[int(n*0.9):]

# 保存
train_data.tofile('data/custom/train.bin')
val_data.tofile('data/custom/val.bin')
```

**训练**:
```bash
python data/custom/prepare.py
python train.py --dataset=custom
```

## 何时使用 vs 替代方案

**使用 nanoGPT 的场景**:
- 学习 GPT 的工作原理
- 实验 Transformer 变体
- 教学/教育目的
- 快速原型开发
- 计算资源有限（可在 CPU 上运行）

**简洁性优势**:
- **约 300 行**: 整个模型在 `model.py` 中
- **约 300 行**: 训练循环在 `train.py` 中
- **易于修改**: 方便进行改动
- **无抽象**: 纯 PyTorch 实现

**替代方案**:
- **HuggingFace Transformers**: 生产环境使用，支持多种模型
- **Megatron-LM**: 大规模分布式训练
- **LitGPT**: 更多架构，生产就绪
- **PyTorch Lightning**: 需要高级框架时

## 常见问题

**问题：CUDA 内存不足**

减小 batch size 或上下文长度:
```python
batch_size = 1  # 从 12 减小
block_size = 512  # 从 1024 减小
gradient_accumulation_steps = 40  # 增加以保持有效 batch
```

**问题：训练太慢**

启用编译（PyTorch 2.0+）:
```python
compile = True  # 2 倍加速
```

使用混合精度:
```python
dtype = 'bfloat16'  # 或 'float16'
```

**问题：生成质量差**

训练更长时间:
```python
max_iters = 10000  # 从 5000 增加
```

降低温度:
```python
# 在 sample.py 中
temperature = 0.7  # 从 1.0 降低
top_k = 200       # 添加 top-k 采样
```

**问题：无法加载 GPT-2 权重**

安装 transformers:
```bash
pip install transformers
```

检查模型名称:
```python
init_from = 'gpt2'  # 有效值: gpt2, gpt2-medium, gpt2-large, gpt2-xl
```

## 进阶主题

**模型架构**: 参见 [references/architecture.md](references/architecture.md)，了解 GPT 块结构、多头注意力和 MLP 层的简单解释。

**训练循环**: 参见 [references/training.md](references/training.md)，了解学习率调度、梯度累积和分布式数据并行设置。

**数据准备**: 参见 [references/data.md](references/data.md)，了解分词策略（字符级 vs BPE）和二进制格式详情。

## 硬件需求

- **莎士比亚（字符级）**:
  - CPU: 5 分钟
  - GPU (T4): 1 分钟
  - 显存: <1GB

- **GPT-2 (124M)**:
  - 1× A100: 约 1 周
  - 8× A100: 约 4 天
  - 显存: 约 16GB 每个 GPU

- **GPT-2 Medium (350M)**:
  - 8× A100: 约 2 周
  - 显存: 约 40GB 每个 GPU

**性能**:
- 使用 `compile=True`: 2 倍加速
- 使用 `dtype=bfloat16`: 50% 内存节省

## 资源

- GitHub: https://github.com/karpathy/nanoGPT ⭐ 48,000+
- 视频: "Let's build GPT" by Andrej Karpathy
- 论文: "Attention is All You Need" (Vaswani et al.)
- OpenWebText: https://huggingface.co/datasets/Skylion007/openwebtext
- 教育价值: 最适合从零开始理解 Transformer


