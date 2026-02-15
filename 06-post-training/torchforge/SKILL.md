---
name: torchforge-rl-training
description: Provides guidance for PyTorch-native agentic RL using torchforge, Meta's library separating infra from algorithms. Use when you want clean RL abstractions, easy algorithm experimentation, or scalable training with Monarch and TorchTitan.
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [Reinforcement Learning, PyTorch, GRPO, SFT, Monarch, TorchTitan, Meta]
dependencies: [torch>=2.9.0, torchtitan>=0.2.0, vllm, monarch]
---

# torchforge: PyTorch 原生智能体强化学习库

torchforge 是 Meta 的 PyTorch 原生强化学习库，它将基础设施关注点与算法关注点分离。它通过自动处理分布式训练、推理和权重同步，让你专注于算法本身，从而实现快速的强化学习研究。

## 何时使用 torchforge

**在以下情况下选择 torchforge:**
- 需要清晰的强化学习算法与基础设施分离
- 需要 PyTorch 原生抽象（无 Ray 依赖）
- 需要轻松进行算法实验（约 100 行代码实现 GRPO、DAPO、SAPO）
- 需要通过 Monarch actor 系统进行可扩展训练
- 需要与 TorchTitan 集成以实现模型并行

**在以下情况下考虑替代方案:**
- 需要生产级稳定性 → 使用 **miles** 或 **verl**
- 需要 Megatron 原生训练 → 使用 **slime**
- torchforge 是实验性的，API 可能会变化

## 核心特性

- **算法隔离**: 无需接触基础设施即可实现强化学习算法
- **可扩展性**: 通过 Monarch 从单 GPU 扩展到数千 GPU
- **现代技术栈**: TorchTitan（训练）、vLLM（推理）、TorchStore（同步）
- **损失函数**: 内置 GRPO、DAPO、CISPO、GSPO、SAPO

## 架构概览

```
┌─────────────────────────────────────────────────────────┐
│ 应用层（你的代码）                                        │
│ - 定义奖励模型、损失函数、采样策略                        │
└─────────────────────┬───────────────────────────────────┘
                      │
┌─────────────────────▼───────────────────────────────────┐
│ Forge API 层                                            │
│ - Episode, Group 数据类                                 │
│ - 服务接口 (async/await)                                │
└─────────────────────┬───────────────────────────────────┘
                      │
┌─────────────────────▼───────────────────────────────────┐
│ 分布式服务 (Monarch)                                    │
│ ├── Trainer (TorchTitan FSDP)                          │
│ ├── Generator (vLLM 推理)                              │
│ ├── Reference Model (冻结的 KL 基线)                    │
│ └── Reward Actors (计算奖励)                            │
└─────────────────────────────────────────────────────────┘
```

## 安装

```bash
# 创建环境
conda create -n forge python=3.12
conda activate forge

# 安装（处理 PyTorch nightly + 依赖）
./scripts/install.sh

# 验证
python -c "import torch, forge, vllm; print('OK')"
```

### ROCm 安装

```bash
./scripts/install_rocm.sh
```

## 快速开始

### SFT 训练（2+ GPU）

```bash
python -m apps.sft.main --config apps/sft/llama3_8b.yaml
```

### GRPO 训练（3+ GPU）

```bash
python -m apps.grpo.main --config apps/grpo/qwen3_1_7b.yaml
```

---

## 工作流 1: 数学推理的 GRPO 训练

此工作流用于训练具有组相对优势的推理模型。

### 前置条件检查清单
- [ ] 3+ GPU（GPU0: trainer, GPU1: ref_model, GPU2: generator）
- [ ] 来自 HuggingFace Hub 的模型
- [ ] 训练数据集（GSM8K、MATH 等）

### 步骤 1: 创建配置

```yaml
# config/grpo_math.yaml
model: "Qwen/Qwen2.5-7B-Instruct"

dataset:
  path: "openai/gsm8k"
  split: "train"
  streaming: true

training:
  batch_size: 4
  learning_rate: 1e-6
  seq_len: 4096
  dtype: bfloat16
  gradient_accumulation_steps: 4

grpo:
  n_samples: 8           # 每个 prompt 的响应数
  clip_low: 0.2
  clip_high: 0.28
  beta: 0.1              # KL 惩罚系数
  temperature: 0.7

services:
  generator:
    procs: 1
    num_replicas: 1
    with_gpus: true
  trainer:
    procs: 1
    num_replicas: 1
    with_gpus: true
  ref_model:
    procs: 1
    num_replicas: 1
    with_gpus: true
```

### 步骤 2: 定义奖励函数

```python
# rewards.py
# 奖励函数位于 forge.data.rewards
from forge.data.rewards import MathReward, ThinkingReward
import re

# 或者定义你自己的奖励函数
class CustomMathReward:
    def __call__(self, prompt: str, response: str, target: str) -> float:
        # 从响应中提取答案
        match = re.search(r'\\boxed{([^}]+)}', response)
        if not match:
            return 0.0

        answer = match.group(1).strip()
        return 1.0 if answer == target else 0.0
```

### 步骤 3: 启动训练

```bash
python -m apps.grpo.main --config config/grpo_math.yaml
```

### 步骤 4: 监控进度
- [ ] 检查 W&B 仪表盘中的损失曲线
- [ ] 验证熵值是否在下降（策略变得更确定）
- [ ] 监控 KL 散度（应保持有界）

---

## 工作流 2: 自定义损失函数

此工作流用于实现新的强化学习算法。

### 步骤 1: 创建损失类

```python
# src/forge/losses/custom_loss.py
import torch
import torch.nn as nn

class CustomLoss(nn.Module):
    def __init__(self, clip_range: float = 0.2, beta: float = 0.1):
        super().__init__()
        self.clip_range = clip_range
        self.beta = beta

    def forward(
        self,
        logprobs: torch.Tensor,
        ref_logprobs: torch.Tensor,
        advantages: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        # 计算重要性比率
        ratio = torch.exp(logprobs - ref_logprobs)

        # 裁剪的策略梯度
        clipped_ratio = torch.clamp(
            ratio,
            1 - self.clip_range,
            1 + self.clip_range
        )
        pg_loss = -torch.min(ratio * advantages, clipped_ratio * advantages)

        # KL 惩罚
        kl = ref_logprobs - logprobs

        # 应用掩码并聚合
        masked_loss = (pg_loss + self.beta * kl) * padding_mask
        loss = masked_loss.sum() / padding_mask.sum()

        return loss
```

### 步骤 2: 集成到应用中

```python
# apps/custom/main.py
from forge.losses.custom_loss import CustomLoss

loss_fn = CustomLoss(clip_range=0.2, beta=0.1)

# 在训练循环中
loss = loss_fn(
    logprobs=logprobs,
    ref_logprobs=ref_logprobs,
    advantages=advantages,
    padding_mask=padding_mask,
)
```

---

## 工作流 3: 多 GPU 分布式训练

此工作流用于扩展到多个 GPU 或节点。

### 分布式配置

```yaml
# config/distributed.yaml
model: "meta-llama/Meta-Llama-3.1-8B-Instruct"

parallelism:
  tensor_parallel_degree: 2    # 跨 GPU 切分模型
  pipeline_parallel_degree: 1
  data_parallel_shard_degree: 2

services:
  generator:
    procs: 2                   # TP=2 需要 2 个进程
    num_replicas: 1
    with_gpus: true
  trainer:
    procs: 2
    num_replicas: 1
    with_gpus: true
```

### 使用 SLURM 启动

```bash
# 提交作业
sbatch --nodes=2 --gpus-per-node=8 run_grpo.sh
```

### 本地启动（多 GPU）

```bash
# 8 GPU 配置
python -m apps.grpo.main \
    --config config/distributed.yaml \
    --trainer.procs 4 \
    --generator.procs 4
```

---

## 核心 API 参考

### 训练批格式

torchforge 使用基于字典的批次进行训练:

```python
# inputs: 包含 torch.Tensor 值的字典列表
inputs = [{"tokens": torch.Tensor}]

# targets: 包含训练信号的字典列表
targets = [{
    "response": torch.Tensor,
    "ref_logprobs": torch.Tensor,
    "advantages": torch.Tensor,
    "padding_mask": torch.Tensor
}]

# train_step 返回 loss 作为浮点数
loss = trainer.train_step(inputs, targets)
```

### Completion

来自 vLLM 的生成输出:

```python
@dataclass
class Completion:
    text: str              # 生成的文本
    token_ids: list[int]   # Token ID
    logprobs: list[float]  # 对数概率
    metadata: dict         # 自定义元数据
```

---

## 内置损失函数

### 损失函数

损失函数位于 `forge.losses` 模块:

```python
from forge.losses import SimpleGRPOLoss, ReinforceLoss

# SimpleGRPOLoss 用于 GRPO 训练
loss_fn = SimpleGRPOLoss(beta=0.1)

# 前向传播
loss = loss_fn(
    logprobs=logprobs,
    ref_logprobs=ref_logprobs,
    advantages=advantages,
    padding_mask=padding_mask
)
```

### ReinforceLoss

```python
from forge.losses.reinforce_loss import ReinforceLoss

# 带可选的重要性比率裁剪
loss_fn = ReinforceLoss(clip_ratio=0.2)
```

---

## 常见问题与解决方案

### 问题: GPU 不足

**症状**: "Insufficient GPU resources" 错误

**解决方案**:
```yaml
# 减少服务需求
services:
  generator:
    procs: 1
    with_gpus: true
  trainer:
    procs: 1
    with_gpus: true
  # 移除 ref_model（使用 generator 权重）
```

或者对参考模型使用 CPU:
```yaml
ref_model:
  with_gpus: false
```

### 问题: 生成期间 OOM

**症状**: vLLM 中 CUDA OOM

**解决方案**:
```yaml
# 减少批次大小
grpo:
  n_samples: 4  # 从 8 减少

# 或者减少序列长度
training:
  seq_len: 2048
```

### 问题: 权重同步缓慢

**症状**: 训练和生成之间长时间暂停

**解决方案**:
```bash
# 启用 RDMA（如果可用）
export TORCHSTORE_USE_RDMA=1

# 或者减少同步频率
training:
  sync_interval: 10  # 每 10 步同步一次
```

### 问题: 策略崩溃

**症状**: 熵降为零，奖励停止提升

**解决方案**:
```yaml
# 增加 KL 惩罚
grpo:
  beta: 0.2  # 从 0.1 增加

# 或者添加熵奖励
training:
  entropy_coef: 0.01
```

---

## 资源

- **文档**: https://meta-pytorch.org/torchforge
- **GitHub**: https://github.com/meta-pytorch/torchforge
- **Discord**: https://discord.gg/YsTYBh6PD9
- **TorchTitan**: https://github.com/pytorch/torchtitan
- **Monarch**: https://github.com/meta-pytorch/monarch

