# MoE 训练指南

基于 DeepSpeed 官方文档和生产实践的完整训练指南。

## 目录
- DeepSpeed MoE 设置
- 训练配置
- PR-MoE（金字塔残差 MoE）
- Mixture-of-Students（MoS）
- 超参数调优
- 生产训练

## DeepSpeed MoE 设置

**来源**：DeepSpeed MoE 教程（https://www.deepspeed.ai/tutorials/mixture-of-experts-nlg/）

### 要求

```bash
# 安装 DeepSpeed v0.6.0 或更高版本
pip install deepspeed>=0.6.0

# 克隆 Megatron-DeepSpeed
git clone https://github.com/microsoft/Megatron-DeepSpeed
cd Megatron-DeepSpeed
pip install -r requirements.txt
```

### 基础 MoE 配置

```json
{
  "train_batch_size": 256,
  "gradient_accumulation_steps": 1,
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
    "drop_tokens": true
  },
  "zero_optimization": {
    "stage": 1
  }
}
```

## 训练参数

### 核心 MoE 参数

**来自 DeepSpeed 文档：**

1. **`--num-experts`**
   - 每个 MoE 层的专家数量
   - 推荐：128 个专家
   - 范围：8-256，取决于规模

2. **`--moe-expert-parallel-size`**
   - 专家并行度
   - 将专家分布到多个 GPU
   - 示例：128 专家 / 8 GPU = 每个 GPU 16 个专家

3. **`--moe-loss-coeff`**
   - MoE 辅助损失系数
   - 推荐：0.01
   - 控制负载均衡强度

4. **`--moe-train-capacity-factor`**
   - 训练容量乘数
   - 默认：1.25
   - 公式：容量 = (token 数/专家数) × 容量因子

5. **`--moe-eval-capacity-factor`**
   - 评估容量乘数
   - 默认：2.0（评估时不丢弃 token）

6. **`--moe-min-capacity`**
   - 最小专家容量
   - 默认：4
   - 确保每个专家处理最小 token 数

7. **`--disable-moe-token-dropping`**
   - 移除专家容量限制
   - 所有 token 都被处理（无丢弃）
   - 可能增加内存使用

### 示例训练脚本

```bash
#!/bin/bash

deepspeed --num_gpus 8 pretrain_gpt_moe.py \
  --tensor-model-parallel-size 1 \
  --pipeline-model-parallel-size 1 \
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
  --lr-warmup-iters 2000 \
  --clip-grad 1.0 \
  --weight-decay 0.1 \
  --num-experts 128 \
  --moe-expert-parallel-size 8 \
  --moe-loss-coeff 0.01 \
  --moe-train-capacity-factor 1.25 \
  --moe-eval-capacity-factor 2.0 \
  --moe-min-capacity 4 \
  --fp16 \
  --deepspeed \
  --deepspeed_config ds_config_moe.json \
  --data-path /path/to/data \
  --vocab-file /path/to/vocab.json \
  --merge-file /path/to/merges.txt \
  --save-interval 5000 \
  --eval-interval 1000 \
  --eval-iters 100
```

## PR-MoE：金字塔残差 MoE

**来源**：DeepSpeed 文档 - 比标准 MoE 参数效率提高 3 倍

### 架构

PR-MoE 使用：
- 每层不同数量的专家（金字塔结构）
- 专家层之间的残差连接
- 更好的参数效率

### 配置

```bash
# PR-MoE 特定参数
--num-experts "[128, 64, 32, 16]" \  # 金字塔：每层不同专家数
--mlp-type residual \                # 使用残差连接
--moe-expert-parallel-size 4 \
--moe-loss-coeff 0.01
```

### 完整 PR-MoE 训练

```bash
deepspeed --num_gpus 8 pretrain_gpt_moe.py \
  --num-layers 24 \
  --hidden-size 1024 \
  --num-attention-heads 16 \
  --seq-length 2048 \
  --max-position-embeddings 2048 \
  --micro-batch-size 4 \
  --global-batch-size 256 \
  --num-experts "[128, 64, 32, 16]" \  # 金字塔结构
  --mlp-type residual \                # 残差 MoE
  --moe-expert-parallel-size 4 \
  --moe-loss-coeff 0.01 \
  --moe-train-capacity-factor 1.25 \
  --fp16 \
  --deepspeed \
  --deepspeed_config ds_config_moe.json \
  --data-path /path/to/data \
  --save-interval 5000
```

**优点**：
- 比标准 MoE 参数效率提高 3 倍
- 相同性能下总参数更少
- 残差连接改善梯度流

## Mixture-of-Students（MoS）

**来源**：DeepSpeed 文档 - MoE 的知识蒸馏

### 概述

MoS = MoE + 知识蒸馏
- 学生：MoE 模型（正在训练）
- 教师：稠密模型（预训练）
- 将知识从稠密教师迁移到稀疏 MoE 学生

### 配置

```bash
# MoS 参数
--mos \                              # 启用 MoS 蒸馏
--load-teacher /path/to/teacher \    # 教师模型检查点
--teacher-forward \                  # 启用教师前向传播
--teacher-model-parallel-size 1
```

### 完整 MoS 训练

```bash
deepspeed --num_gpus 8 pretrain_gpt_moe.py \
  --num-layers 24 \
  --hidden-size 1024 \
  --num-attention-heads 16 \
  --num-experts 128 \
  --moe-expert-parallel-size 8 \
  --moe-loss-coeff 0.01 \
  --mos \                                    # 启用 MoS
  --load-teacher /path/to/dense/teacher \    # 教师检查点
  --teacher-forward \
  --teacher-model-parallel-size 1 \
  --fp16 \
  --deepspeed \
  --deepspeed_config ds_config_moe.json \
  --data-path /path/to/data
```

### 分阶段蒸馏

**推荐**：提前停止蒸馏

```python
# 在训练循环中
if iteration < 400000:
    # 使用 MoS（蒸馏）
    loss = moe_loss + distillation_loss
else:
    # 停止蒸馏，仅训练 MoE
    loss = moe_loss
```

**优点**：
- 更快收敛
- 更好的最终性能
- 保留教师知识的同时允许 MoE 专业化

## 超参数调优

### 学习率

**关键洞察**：MoE 需要比稠密模型更低的学习率

```bash
# 稠密模型
--lr 0.0006 \
--min-lr 0.00006

# MoE 模型（低 3-6 倍）
--lr 0.0001 \        # 更低！
--min-lr 0.00001
```

### 学习率衰减

**为 MoE 延长衰减计划**：

```bash
# 稠密模型
--lr-decay-iters 300000 \
--lr-warmup-iters 2000

# MoE 模型（长 1.5-2 倍）
--lr-decay-iters 500000 \   # 延长！
--lr-warmup-iters 2000
```

### 容量因子

**根据内存/速度权衡调优**：

```json
{
  "moe": {
    // 训练：较低容量（更快，丢弃 token）
    "train_capacity_factor": 1.0,   // 激进
    "train_capacity_factor": 1.25,  // 平衡（推荐）
    "train_capacity_factor": 1.5,   // 保守

    // 评估：较高容量（不丢弃）
    "eval_capacity_factor": 2.0     // 标准
  }
}
```

### 负载均衡系数

```json
{
  "moe": {
    "moe_loss_coeff": 0.001,  // 弱均衡
    "moe_loss_coeff": 0.01,   // 标准（推荐）
    "moe_loss_coeff": 0.1     // 强均衡
  }
}
```

**规则**：如果负载不均衡持续存在，增加系数

## 生产训练

### 性能基准

**来自 DeepSpeed 文档：**

标准 MoE：
- 比稠密模型**训练成本降低 5 倍**
- 使用 PR-MoE **模型大小减少 3 倍**

示例：
- 稠密 13B 模型：100% 成本
- MoE 13B（128 专家）：20% 成本（快 5 倍）
- PR-MoE 13B：15% 成本 + 参数减少 3 倍

### 推荐数据集

**The Pile** - 公开可用的训练数据集
- 800GB 多样化文本
- MoE 训练的标准基准
- DeepSpeed 示例中使用

### 示例配置

**小型 MoE（8 专家）**：

```bash
deepspeed --num_gpus 4 pretrain_gpt_moe.py \
  --num-layers 12 \
  --hidden-size 768 \
  --num-attention-heads 12 \
  --num-experts 8 \
  --moe-expert-parallel-size 2 \
  --global-batch-size 128 \
  --fp16
```

**中型 MoE（64 专家）**：

```bash
deepspeed --num_gpus 16 pretrain_gpt_moe.py \
  --num-layers 24 \
  --hidden-size 1024 \
  --num-attention-heads 16 \
  --num-experts 64 \
  --moe-expert-parallel-size 8 \
  --global-batch-size 256 \
  --fp16
```

**大型 MoE（128 专家）**：

```bash
deepspeed --num_gpus 32 pretrain_gpt_moe.py \
  --num-layers 32 \
  --hidden-size 2048 \
  --num-attention-heads 32 \
  --num-experts 128 \
  --moe-expert-parallel-size 16 \
  --global-batch-size 512 \
  --fp16
```

### 监控

需要跟踪的关键指标：

```python
# 专家负载均衡
expert_counts = [expert.token_count for expert in experts]
load_imbalance = max(expert_counts) / min(expert_counts)

# 应该接近 1.0（完美均衡）
# 如果 > 2.0，增加 moe_loss_coeff

# 专家利用率
utilized_experts = sum(count > 0 for count in expert_counts)
utilization_rate = utilized_experts / num_experts

# 应该接近 1.0（所有专家都被使用）

# Token 丢弃率
dropped_tokens = total_tokens - processed_tokens
drop_rate = dropped_tokens / total_tokens

# 训练期间应该较低（<5%）
```

## 故障排除

### 问题：负载不均衡

**症状**：某些专家获得大部分 token

**解决方案**：
1. 增加 `moe_loss_coeff`（0.01 → 0.1）
2. 降低 `train_capacity_factor`（强制重新分配）
3. 向路由器 logits 添加噪声（门控网络）

### 问题：内存使用过高

**解决方案**：
1. 启用 ZeRO Stage 1 或 2
2. 降低 `train_capacity_factor`
3. 启用 `drop_tokens`
4. 增加 `moe_expert_parallel_size`

### 问题：训练不稳定

**解决方案**：
1. 降低学习率
2. 增加预热步数
3. 使用梯度裁剪（`--clip-grad 1.0`）
4. 降低路由器 z-loss 系数

## 资源

- **DeepSpeed MoE 教程**：https://www.deepspeed.ai/tutorials/mixture-of-experts-nlg/
- **Megatron-DeepSpeed**：https://github.com/microsoft/Megatron-DeepSpeed
- **示例脚本**：`examples_deepspeed/MoE/`
