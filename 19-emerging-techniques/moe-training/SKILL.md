---
name: moe-training
description: 使用 DeepSpeed 或 HuggingFace 训练混合专家（MoE）模型。适用于在有限算力下训练大规模模型（相比稠密模型降低 5 倍成本）、实现稀疏架构如 Mixtral 8x7B 或 DeepSeek-V3，或在算力不按比例增加的情况下扩展模型容量。涵盖 MoE 架构、路由机制、负载均衡、专家并行和推理优化。
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [Emerging Techniques, MoE, Mixture Of Experts, Sparse Models, DeepSpeed, Expert Parallelism, Mixtral, DeepSeek, Routing, Load Balancing, Efficient Training]
dependencies: [deepspeed, transformers, torch, accelerate]
---

# MoE 训练：混合专家

## 何时使用此 Skill

在以下情况下使用 MoE 训练：
- **在有限算力下训练更大的模型**（相比稠密模型降低 5 倍成本）
- **在不按比例增加算力的情况下扩展模型容量**
- **在相同计算预算下获得比稠密模型更好的性能**
- **为不同领域/任务/语言专门化专家**
- **通过稀疏激活降低推理延迟**（Mixtral 中仅激活 13B/47B 参数）
- **实现 SOTA 模型**，如 Mixtral 8x7B、DeepSeek-V3、Switch Transformers

**知名 MoE 模型**：Mixtral 8x7B (Mistral AI)、DeepSeek-V3、Switch Transformers (Google)、GLaM (Google)、NLLB-MoE (Meta)

## 安装

```bash
# 支持 MoE 的 DeepSpeed
pip install deepspeed>=0.6.0

# 用于大规模训练的 Megatron-DeepSpeed
git clone https://github.com/microsoft/Megatron-DeepSpeed
cd Megatron-DeepSpeed
pip install -r requirements.txt

# 替代方案：HuggingFace Transformers
pip install transformers accelerate
```

## 快速入门

### 基本 MoE 架构

```python
import torch
import torch.nn as nn

class MoELayer(nn.Module):
    """稀疏混合专家层。"""

    def __init__(self, hidden_size, num_experts=8, top_k=2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k

        # 专家网络（FFN）
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size, 4 * hidden_size),
                nn.GELU(),
                nn.Linear(4 * hidden_size, hidden_size)
            )
            for _ in range(num_experts)
        ])

        # 门控网络（路由器）
        self.gate = nn.Linear(hidden_size, num_experts)

    def forward(self, x):
        # x shape: (batch_size, seq_len, hidden_size)
        batch_size, seq_len, hidden_size = x.shape

        # 展平以便路由
        x_flat = x.view(-1, hidden_size)  # (batch_size * seq_len, hidden_size)

        # 计算门控分数
        gate_logits = self.gate(x_flat)  # (batch_size * seq_len, num_experts)

        # Top-k 路由
        gate_scores = torch.softmax(gate_logits, dim=-1)
        topk_scores, topk_indices = torch.topk(gate_scores, self.top_k, dim=-1)

        # 归一化 top-k 分数
        topk_scores = topk_scores / topk_scores.sum(dim=-1, keepdim=True)

        # 分发并组合专家输出
        output = torch.zeros_like(x_flat)

        for i in range(self.top_k):
            expert_idx = topk_indices[:, i]
            expert_scores = topk_scores[:, i].unsqueeze(-1)

            # 将 token 路由到专家
            for expert_id in range(self.num_experts):
                mask = (expert_idx == expert_id)
                if mask.any():
                    expert_input = x_flat[mask]
                    expert_output = self.experts[expert_id](expert_input)
                    output[mask] += expert_scores[mask] * expert_output

        # 恢复形状
        return output.view(batch_size, seq_len, hidden_size)
```

### DeepSpeed MoE 训练

```bash
# MoE 训练脚本
deepspeed pretrain_gpt_moe.py \
  --num-layers 24 \
  --hidden-size 1024 \
  --num-attention-heads 16 \
  --seq-length 2048 \
  --max-position-embeddings 2048 \
  --micro-batch-size 4 \
  --global-batch-size 256 \
  --train-iters 500000 \
  --lr 0.0001 \
  --min-lr 0.00001 \
  --lr-decay-style cosine \
  --num-experts 128 \
  --moe-expert-parallel-size 4 \
  --moe-loss-coeff 0.01 \
  --moe-train-capacity-factor 1.25 \
  --moe-eval-capacity-factor 2.0 \
  --fp16 \
  --deepspeed_config ds_config.json
```

## 核心概念

### 1. MoE 架构

**关键组件：**
- **专家（Experts）**：多个专门化的 FFN 网络（通常 8-128 个）
- **路由器/门控（Router/Gate）**：学习选择使用哪些专家的网络
- **Top-k 路由**：每个 token 仅激活 k 个专家（k=1 或 k=2）
- **负载均衡**：确保专家利用率均匀

```
输入 Token
    ↓
路由器（门控网络）
    ↓
Top-k 专家选择（例如，8 个中选 2 个）
    ↓
专家 1（权重：0.6）+ 专家 5（权重：0.4）
    ↓
加权组合
    ↓
输出
```

### 2. 路由机制

**Top-1 路由（Switch Transformer）：**
```python
# 最简单的路由：每个 token 一个专家
gate_logits = router(x)  # (batch, seq_len, num_experts)
expert_idx = torch.argmax(gate_logits, dim=-1)  # 硬路由
```

**Top-2 路由（Mixtral）：**
```python
# Top-2：每个 token 两个专家
gate_scores = torch.softmax(router(x), dim=-1)
top2_scores, top2_indices = torch.topk(gate_scores, k=2, dim=-1)

# 归一化分数
top2_scores = top2_scores / top2_scores.sum(dim=-1, keepdim=True)

# 组合专家输出
output = (top2_scores[:, :, 0:1] * expert_outputs[top2_indices[:, :, 0]] +
          top2_scores[:, :, 1:2] * expert_outputs[top2_indices[:, :, 1]])
```

**专家选择路由（Expert Choice Routing）：**
```python
# 专家选择 top-k token（而不是 token 选择专家）
# 保证完美的负载均衡
expert_scores = router(x).transpose(-1, -2)  # (batch, num_experts, seq_len)
topk_tokens = torch.topk(expert_scores, k=capacity_per_expert, dim=-1)
```

### 3. 负载均衡

**辅助损失（Auxiliary Loss）：**
```python
def load_balancing_loss(gate_logits, expert_indices, num_experts):
    """鼓励均匀的专家使用。"""
    # 路由到每个专家的 token 比例
    expert_counts = torch.bincount(expert_indices.flatten(), minlength=num_experts)
    expert_fraction = expert_counts.float() / expert_indices.numel()

    # 每个专家的门控概率（跨 token 平均）
    gate_probs = torch.softmax(gate_logits, dim=-1).mean(dim=0)

    # 辅助损失：鼓励对齐
    aux_loss = num_experts * (expert_fraction * gate_probs).sum()

    return aux_loss

# 添加到主损失
total_loss = language_model_loss + 0.01 * load_balancing_loss(...)
```

**路由器 Z-Loss（稳定性）：**
```python
def router_z_loss(logits):
    """鼓励路由器具有更低的熵（更果断）。"""
    z_loss = torch.logsumexp(logits, dim=-1).pow(2).mean()
    return z_loss

total_loss = lm_loss + 0.01 * aux_loss + 0.001 * router_z_loss(gate_logits)
```

### 4. 专家并行

```python
# DeepSpeed 配置
{
  "train_batch_size": 256,
  "fp16": {"enabled": true},
  "moe": {
    "enabled": true,
    "num_experts": 128,
    "expert_parallel_size": 8,  # 将 128 个专家分布到 8 个 GPU
    "capacity_factor": 1.25,    # 专家容量 = tokens_per_batch * capacity_factor / num_experts
    "drop_tokens": true,        # 丢弃超过容量的 token
    "use_residual": false
  }
}
```

## 训练配置

### DeepSpeed MoE 配置

```json
{
  "train_batch_size": 256,
  "gradient_accumulation_steps": 1,
  "optimizer": {
    "type": "Adam",
    "params": {
      "lr": 0.0001,
      "betas": [0.9, 0.999],
      "eps": 1e-8
    }
  },
  "fp16": {
    "enabled": true,
    "loss_scale": 0,
    "initial_scale_power": 16
  },
  "moe": {
    "enabled": true,
    "num_experts": 128,
    "expert_parallel_size": 8,
    "moe_loss_coeff": 0.01,
    "train_capacity_factor": 1.25,
    "eval_capacity_factor": 2.0,
    "min_capacity": 4,
    "drop_tokens": true,
    "use_residual": false,
    "use_tutel": false
  },
  "zero_optimization": {
    "stage": 1
  }
}
```

### 训练脚本

```bash
#!/bin/bash

# Mixtral 风格的 MoE 训练
deepspeed --num_gpus 8 pretrain_moe.py \
  --model-parallel-size 1 \
  --num-layers 32 \
  --hidden-size 4096 \
  --num-attention-heads 32 \
  --seq-length 2048 \
  --max-position-embeddings 4096 \
  --micro-batch-size 2 \
  --global-batch-size 256 \
  --train-iters 500000 \
  --save-interval 5000 \
  --eval-interval 1000 \
  --eval-iters 100 \
  --lr 0.0001 \
  --min-lr 0.00001 \
  --lr-decay-style cosine \
  --lr-warmup-iters 2000 \
  --clip-grad 1.0 \
  --weight-decay 0.1 \
  --num-experts 8 \
  --moe-expert-parallel-size 4 \
  --moe-loss-coeff 0.01 \
  --moe-train-capacity-factor 1.25 \
  --moe-eval-capacity-factor 2.0 \
  --disable-moe-token-dropping \
  --fp16 \
  --deepspeed \
  --deepspeed_config ds_config_moe.json \
  --data-path /path/to/data \
  --vocab-file /path/to/vocab.json \
  --merge-file /path/to/merges.txt
```

## 高级模式

### Mixtral 8x7B 架构

```python
class MixtralMoEBlock(nn.Module):
    """Mixtral 风格的 MoE 块，包含 8 个专家，top-2 路由。"""

    def __init__(self, config):
        super().__init__()
        self.hidden_dim = config.hidden_size
        self.ffn_dim = config.intermediate_size
        self.num_experts = config.num_local_experts  # 8
        self.top_k = config.num_experts_per_tok       # 2

        # 8 个专家 FFN
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.hidden_dim, self.ffn_dim, bias=False),
                nn.SiLU(),
                nn.Linear(self.ffn_dim, self.hidden_dim, bias=False)
            )
            for _ in range(self.num_experts)
        ])

        # 路由器
        self.gate = nn.Linear(self.hidden_dim, self.num_experts, bias=False)

    def forward(self, hidden_states):
        batch_size, sequence_length, hidden_dim = hidden_states.shape

        # 展平
        hidden_states = hidden_states.view(-1, hidden_dim)

        # 路由器 logits
        router_logits = self.gate(hidden_states)  # (batch * seq_len, num_experts)

        # Softmax 和 top-2
        routing_weights = torch.softmax(router_logits, dim=1)
        routing_weights, selected_experts = torch.topk(routing_weights, self.top_k, dim=-1)

        # 归一化路由权重
        routing_weights /= routing_weights.sum(dim=-1, keepdim=True)

        # 初始化输出
        final_hidden_states = torch.zeros_like(hidden_states)

        # 路由到专家
        for expert_idx in range(self.num_experts):
            expert_layer = self.experts[expert_idx]
            idx, top_x = torch.where(selected_experts == expert_idx)

            if idx.shape[0] == 0:
                continue

            # 当前专家的 token
            current_hidden_states = hidden_states[idx]

            # 专家前向传播
            current_hidden_states = expert_layer(current_hidden_states)

            # 按路由分数加权
            current_hidden_states *= routing_weights[idx, top_x, None]

            # 累加
            final_hidden_states.index_add_(0, idx, current_hidden_states)

        # 恢复形状
        return final_hidden_states.view(batch_size, sequence_length, hidden_dim)
```

### PR-MoE（金字塔残差 MoE）

```bash
# DeepSpeed PR-MoE：3 倍更好的参数效率
deepspeed pretrain_gpt_moe.py \
  --num-layers 24 \
  --hidden-size 1024 \
  --num-attention-heads 16 \
  --num-experts "[128, 64, 32, 16]" \
  --mlp-type residual \
  --moe-expert-parallel-size 4 \
  --moe-loss-coeff 0.01 \
  --fp16
```

## 最佳实践

### 1. 专家数量选择

```python
# 经验法则：更多专家 = 更大容量，但收益递减
# 典型配置：
# - 小型模型（1B-7B）：8-16 个专家
# - 中型模型（7B-30B）：8-64 个专家
# - 大型模型（30B+）：64-256 个专家

# 示例：Mixtral 8x7B
# 总参数：47B（8 个专家 × 每个 7B）
# 激活参数：13B（2 个专家 × 每个 7B，top-2 路由）
# 效率：47B 容量，13B 计算
```

### 2. 容量因子调优

```python
# 容量 = (tokens_per_batch / num_experts) * capacity_factor

# 训练：较低容量（更快，丢弃部分 token）
train_capacity_factor = 1.25  # 25% 缓冲

# 评估：较高容量（不丢弃）
eval_capacity_factor = 2.0    # 100% 缓冲

# 公式：
expert_capacity = int((seq_len * batch_size / num_experts) * capacity_factor)
```

### 3. 学习率指南

```python
# MoE 模型需要比稠密模型更低的学习率
# - 稠密模型：lr = 6e-4
# - MoE 模型：lr = 1e-4（低 3-6 倍）

# 同时延长衰减计划
dense_lr_decay_iters = 300000
moe_lr_decay_iters = 500000  # 延长 1.5-2 倍
```

### 4. 损失系数调优

```python
# 从标准值开始
moe_loss_coeff = 0.01    # 辅助损失（负载均衡）
router_z_loss_coeff = 0.001  # 路由器熵（稳定性）

# 如果负载不均衡持续存在，增加辅助损失
if max_expert_usage / min_expert_usage > 2.0:
    moe_loss_coeff = 0.1  # 更强的负载均衡

# 如果训练不稳定，增加 z-loss
if grad_norm > 10.0:
    router_z_loss_coeff = 0.01
```

### 5. 避免常见陷阱

```python
# ❌ 错误：使用与稠密模型相同的学习率
optimizer = Adam(model.parameters(), lr=6e-4)

# ✅ 正确：MoE 使用更低的学习率
optimizer = Adam([
    {'params': model.non_moe_params, 'lr': 6e-4},
    {'params': model.moe_params, 'lr': 1e-4}
])

# ❌ 错误：没有负载均衡
loss = lm_loss

# ✅ 正确：添加辅助损失
loss = lm_loss + 0.01 * aux_loss + 0.001 * z_loss

# ❌ 错误：小数据集使用过多专家
num_experts = 128  # 过拟合风险

# ✅ 正确：专家数量与数据多样性匹配
num_experts = 8  # 更适合小数据集
```

## 推理优化

### 稀疏推理

```python
# 仅激活 top-k 专家（巨大的内存节省）
@torch.no_grad()
def moe_inference(x, model, top_k=2):
    """稀疏 MoE 推理：仅加载 k 个专家。"""
    # 路由器
    gate_logits = model.gate(x)
    topk_scores, topk_indices = torch.topk(
        torch.softmax(gate_logits, dim=-1),
        k=top_k,
        dim=-1
    )

    # 仅加载和运行 top-k 专家
    output = torch.zeros_like(x)
    for i in range(top_k):
        expert_idx = topk_indices[:, i]
        # 如果需要，从磁盘/卸载中加载专家
        expert = model.load_expert(expert_idx)
        output += topk_scores[:, i:i+1] * expert(x)

    return output
```

## 资源

- **DeepSpeed MoE 教程**: https://www.deepspeed.ai/tutorials/mixture-of-experts-nlg/
- **Mixtral 论文**: https://arxiv.org/abs/2401.04088
- **Switch Transformers**: https://arxiv.org/abs/2101.03961
- **HuggingFace MoE 指南**: https://huggingface.co/blog/moe
- **NVIDIA MoE 博客**: https://developer.nvidia.com/blog/applying-mixture-of-experts-in-llm-architectures/

## 另见

- `references/architectures.md` - MoE 模型架构（Mixtral、Switch、DeepSeek-V3）
- `references/training.md` - 高级训练技术和优化
- `references/inference.md` - 生产部署和服务模式


