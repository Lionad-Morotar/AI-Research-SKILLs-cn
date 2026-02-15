---
name: miles-rl-training
description: Provides guidance for enterprise-grade RL training using miles, a production-ready fork of slime. Use when training large MoE models with FP8/INT4, needing train-inference alignment, or requiring speculative RL for maximum throughput.
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [Reinforcement Learning, MoE, FP8, INT4, Enterprise, SGLang, Megatron-LM]
dependencies: [sglang-router>=0.2.3, ray, torch>=2.0.0, transformers>=4.40.0]
---

# miles: 面向大规模模型训练的企业级 RL 框架

miles 是一个高性能、企业级的强化学习（RL）框架，专为大规模模型后训练优化而设计。作为 slime 的生产级分支，它解决了 MoE 训练稳定性、低精度训练以及训练-推理对齐等关键挑战。

## 何时使用 miles

**在以下场景选择 miles:**
- 训练 1TB+ MoE 模型（DeepSeek V3、Qwen3-MoE）
- FP8 或 INT4 量化感知训练
- 逐位一致的训练-推理对齐
- 推测式 RL 以获得最大吞吐量
- 需要企业支持的生产稳定性

**在以下场景考虑替代方案:**
- 你需要研究级的原始版本 → 使用 **slime**
- 你需要灵活的后端切换 → 使用 **verl**
- 你想要 PyTorch 原生抽象 → 使用 **torchforge**

## 核心特性

### 低精度训练
- **统一 FP8**: 推理和训练全流程使用 FP8
- **INT4 QAT**: 单机 VRAM（H200）上训练 1TB 模型
- **Rollout Routing Replay (R3)**: MoE 的逐位专家对齐

### 性能优化
- **推测式 RL**: 使用在线 SFT 草稿模型实现 25%+ 的 rollout 加速
- **零拷贝权重同步**: CUDA IPC 零拷贝映射
- **部分 Rollout**: 复用半完成的轨迹

### 训练-推理对齐
- **TIS/MIS**: 用于离策略校正的截断/掩码重要性采样
- **内核级优化**: FlashAttention-3、DeepGEMM 集成

## 安装

```bash
# 推荐方式: Docker
docker pull radixark/miles:latest
docker run --rm --gpus all --ipc=host --shm-size=16g \
  -it radixark/miles:latest /bin/bash

# 从源码安装
git clone https://github.com/radixark/miles.git
cd miles
pip install -r requirements.txt
pip install -e .
```

## 快速开始

miles 继承了 slime 的配置系统。基础训练：

```bash
python train.py \
    --advantage-estimator grpo \
    --model-name qwen3-30b-a3b \
    --hf-checkpoint /path/to/qwen3-30b-a3b-hf \
    --rollout-batch-size 512 \
    --n-samples-per-prompt 8
```

---

## 工作流 1: 大规模 MoE 训练

此工作流用于训练 DeepSeek V3 或 Qwen3-MoE 等大规模 MoE 模型。

### 前置条件清单
- [ ] 支持 FP8 的 H100/H200 GPU
- [ ] MoE 模型（DeepSeek V3、Qwen3-MoE）
- [ ] 包含 miles 的 Docker 环境

### 步骤 1: 环境配置

```bash
# FP8 块缩放（推荐用于稳定性）
export NVTE_FP8_BLOCK_SCALING_FP32_SCALES=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
```

### 步骤 2: 配置训练

```bash
python train.py \
    --actor-num-gpus-per-node 8 \
    --rollout-num-gpus 8 \
    --hf-checkpoint /path/to/deepseek-v3 \
    --advantage-estimator grpo \
    --tensor-model-parallel-size 8 \
    --expert-model-parallel-size 4 \
    --prompt-data /path/to/data.jsonl \
    --num-rollout 3000
```

### 验证清单
- [ ] 模型加载无错误
- [ ] 路由决策一致
- [ ] 损失值无 NaN/Inf

---

## 工作流 2: 推测式 RL 训练

此工作流使用 EAGLE 推测解码实现最大的 rollout 吞吐量。

### 推测式 RL 工作原理

1. 小型草稿模型生成候选 token
2. 目标模型并行验证
3. 通过在线 SFT 更新草稿模型以跟踪策略

### 步骤 1: 启用推测解码

miles 通过 SGLang 支持 EAGLE 推测解码：

```bash
python train.py \
    --actor-num-gpus-per-node 8 \
    --hf-checkpoint /path/to/target-model \
    --sglang-speculative-algorithm EAGLE \
    --sglang-speculative-num-steps 3 \
    --sglang-speculative-eagle-topk 1 \
    --sglang-speculative-num-draft-tokens 4 \
    --sglang-speculative-draft-model-path /path/to/draft-model \
    --advantage-estimator grpo \
    --prompt-data /path/to/data.jsonl
```

### 步骤 2: 启用在线 MTP 训练（可选）

在训练过程中对草稿模型进行在线 SFT：

```bash
--mtp-num-layers 1 \
--enable-mtp-training \
--mtp-loss-scaling-factor 0.2
```

**注意**: 在线 MTP 训练需要包含 MTP 权重的 torch dist 检查点。从 HuggingFace 转换检查点时需添加 `--mtp-num-layers 1`。

### 预期加速效果

- **标准 rollout**: 基准
- **推测式 RL**: rollout 加速 25-40%
- **配合部分 rollout**: 额外 10-15% 吞吐量提升

---

## 配置参考

miles 继承了 slime 的所有参数。完整列表请参见 [slime API 参考](../slime/references/api-reference.md)。

### 集群资源（来自 slime）

```bash
--actor-num-nodes 1
--actor-num-gpus-per-node 8
--rollout-num-gpus 8
--rollout-num-gpus-per-engine 2
--colocate
```

### Megatron 并行（来自 slime）

```bash
--tensor-model-parallel-size 8
--pipeline-model-parallel-size 2
--expert-model-parallel-size 4    # MoE 专家并行
```

### 推测解码（miles 特有）

```bash
--sglang-speculative-algorithm EAGLE
--sglang-speculative-num-steps 3
--sglang-speculative-eagle-topk 1
--sglang-speculative-num-draft-tokens 4
--sglang-enable-draft-weights-cpu-backup
--sglang-speculative-draft-model-path /your/draft/model/path
```

### 在线 MTP 训练（miles 特有）

```bash
--mtp-num-layers 1
--enable-mtp-training
--mtp-loss-scaling-factor 0.2
```

---

## 核心特性（概念说明）

以下特性在 miles 中有文档记录，但具体 CLI 标志可能有所不同。请查阅 miles 仓库获取最新配置。

### 统一 FP8 流水线

端到端的 FP8 采样和训练，消除导致 MoE 模型中 RL 崩溃的量化差异。

### Rollout Routing Replay (R3)

在 SGLang 推理期间记录专家路由决策，并在 Megatron 训练期间重放，实现逐位专家对齐。

**R3 工作原理**:
1. 在 SGLang 推理期间，记录专家路由决策
2. 路由决策存储在 `sample.rollout_routed_experts` 中
3. 在 Megatron 训练期间，重放路由而非重新计算
4. 确保训练和推理之间的专家选择完全一致

### INT4 量化感知训练

支持单机部署 1TB+ 模型（例如在 H200 上）。

**INT4 内存节省**:

| 模型大小 | BF16 VRAM | INT4 VRAM | 降低比例 |
|----------|-----------|-----------|----------|
| 70B | 140GB | 45GB | 3.1x |
| 235B | 470GB | 150GB | 3.1x |
| 671B | 1.3TB | 420GB | 3.1x |

### 训练-推理对齐

miles 通过以下方式实现训练和推理之间的"精确 0 KL 散度"：
- Flash Attention 3
- DeepGEMM
- 来自 Thinking Machines Lab 的批次不变内核
- `torch.compile` 集成

---

## Sample 数据结构

miles 使用与 slime 相同的 `Sample` 数据类，并添加了 `rollout_routed_experts` 字段用于 MoE 路由重放：

```python
@dataclass
class Sample:
    prompt: str | list[dict]
    tokens: list[int]
    response: str
    reward: float | dict
    loss_mask: list[int]
    status: Status
    metadata: dict
    rollout_log_probs: list[float]
    rollout_routed_experts: list[list[int]]  # 用于 R3 的 MoE 路由
```

完整的 Sample 定义请参见 [slime API 参考](../slime/references/api-reference.md)。

---

## 常见问题与解决方案

### 问题: FP8 训练崩溃

**症状**: 损失爆炸，出现 NaN 值

**解决方案**:
- 使用块缩放: `export NVTE_FP8_BLOCK_SCALING_FP32_SCALES=1`
- 降低学习率: `--lr 5e-7`
- 确保 MoE 路由在训练/推理之间一致

### 问题: 推测草稿漂移

**症状**: 随时间推移接受率降低

**解决方案**:
- 启用在线 MTP 训练以保持草稿模型对齐
- 减少推测步数: `--sglang-speculative-num-steps 2`
- 使用 CPU 备份: `--sglang-enable-draft-weights-cpu-backup`

### 问题: 训练-推理不匹配

**症状**: 策略发散，奖励崩溃

**解决方案**:
- 使用 TIS 进行离策略校正: `--use-tis --tis-threshold 0.9`
- 验证 SGLang 和 Megatron 之间的 log probs 匹配
- 对 MoE 模型启用 R3

---

## 支持的模型

| 系列 | 模型 | MoE 支持 |
|------|------|----------|
| DeepSeek | R1, V3, V3.2 | 完整支持 |
| Qwen | 2, 2.5, 3（包括 MoE） | 完整支持 |
| Llama | 3, 3.1, 3.3, 4 | 仅稠密 |
| Gemma | 2, 3, 3N | 仅稠密 |
| GLM | 4.5, 4.6, 4.7 | 仅稠密 |
| MiniMax | M2, M2.1 | 完整支持 |

---

## 资源

- **GitHub**: https://github.com/radixark/miles
- **介绍博客**: https://lmsys.org/blog/2025-11-19-miles/
- **Slime（上游）**: https://github.com/THUDM/slime
- **SGLang**: https://github.com/sgl-project/sglang

