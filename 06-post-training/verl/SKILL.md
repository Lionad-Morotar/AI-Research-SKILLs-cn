---
name: verl-rl-training
description: 提供使用 verl（火山引擎 RL）进行大语言模型强化学习训练的指导。适用于在灵活的基础设施后端上实现 RLHF、GRPO、PPO 或其他大语言模型后训练强化学习算法的大规模训练场景。
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [Reinforcement Learning, RLHF, GRPO, PPO, Post-Training, Distributed Training]
dependencies: [verl>=0.3.0, torch>=2.0.0, ray>=2.41.0, vllm>=0.8.2, transformers>=4.40.0]
---

# verl：火山引擎大语言模型强化学习

verl 是字节跳动 Seed 团队开发的一个灵活、高效且生产就绪的大语言模型强化学习训练库。它实现了 HybridFlow 框架（EuroSys 2025），并支撑了 Doubao-1.5-pro 等模型在数学基准测试中达到 O1 级别性能。

## 何时使用 verl

**在以下场景选择 verl：**
- 大规模生产级强化学习训练（已测试至 671B 参数）
- 需要灵活切换后端（FSDP ↔ Megatron-LM ↔ vLLM ↔ SGLang）
- 支持多种强化学习算法（PPO、GRPO、RLOO、REINFORCE++、DAPO）
- 支持工具调用的多轮 rollout，适用于智能体工作流
- 视觉语言模型强化学习训练

**在以下场景考虑替代方案：**
- 需要 Megatron 原生训练 → 使用 **slime** 或 **miles**
- 需要带有 Monarch 的 PyTorch 原生抽象 → 使用 **torchforge**
- 只需要简单的 SFT/DPO → 使用 **TRL** 或 **Axolotl**

## 核心特性

- **训练后端**：FSDP、FSDP2、Megatron-LM
- **Rollout 引擎**：vLLM、SGLang、HuggingFace Transformers
- **算法**：PPO、GRPO、DAPO、RLOO、ReMax、REINFORCE++、SPIN、SPPO
- **模型**：Qwen-3、Llama-3.1、DeepSeek、Gemma-2（0.5B 到 671B）
- **高级功能**：LoRA RL、序列并行、专家并行、多轮工具

## 安装

```bash
# 方式 1：pip 安装
pip install verl[vllm]  # 或 verl[sglang] 用于 SGLang 后端

# 方式 2：Docker（生产环境推荐）
docker pull verlai/verl:vllm011.latest

# 方式 3：从源码安装
git clone https://github.com/volcengine/verl.git
cd verl && pip install -e .[vllm,math]
```

## 快速开始：GRPO 训练

```bash
python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=~/data/gsm8k/train.parquet \
    actor_rollout_ref.model.path=Qwen/Qwen2.5-7B \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.actor.use_kl_loss=True \
    trainer.n_gpus_per_node=8
```

## 核心架构

verl 使用 **HybridFlow** 编程模型，将控制流与计算分离：

```
┌─────────────────────────────────────────────────────────┐
│ 单进程控制器 (Ray)                                       │
│ - 编排：rollout → reward → train → sync                 │
└─────────────────────┬───────────────────────────────────┘
                      │
┌─────────────────────▼───────────────────────────────────┐
│ 多进程 Worker                                           │
│ ├── ActorRolloutRefWorker（策略 + 生成）                │
│ ├── CriticWorker（价值估计，仅 PPO）                    │
│ └── RewardManager（基于模型或基于规则的奖励）           │
└─────────────────────────────────────────────────────────┘
```

---

## 工作流 1：使用 GRPO 进行数学推理

此工作流用于在 GSM8K 或 MATH 等数学任务上训练推理模型。

### 前置条件检查清单
- [ ] 拥有 8+ GPU 的集群（推荐 H100）
- [ ] 包含 `prompt` 和 `reward_model` 列的 parquet 格式数据集
- [ ] 来自 HuggingFace Hub 的基础模型

### 步骤 1：准备数据集

```python
import pandas as pd

data = [
    {
        "prompt": [{"role": "user", "content": "15 + 27 等于多少？"}],
        "reward_model": {"ground_truth": "42"}
    },
    # ... 更多示例
]
df = pd.DataFrame(data)
df.to_parquet("train.parquet")
```

### 步骤 2：定义奖励函数

```python
# reward_function.py
import re

def compute_reward(responses, ground_truths):
    rewards = []
    for response, gt in zip(responses, ground_truths):
        # 从响应中提取答案
        match = re.search(r'\\boxed{([^}]+)}', response)
        if match and match.group(1).strip() == gt.strip():
            rewards.append(1.0)
        else:
            rewards.append(0.0)
    return rewards
```

### 步骤 3：创建训练配置

```yaml
# config/grpo_math.yaml
algorithm:
  adv_estimator: grpo
  gamma: 1.0
  lam: 1.0

data:
  train_files: /path/to/train.parquet
  val_files: /path/to/val.parquet
  train_batch_size: 256
  max_prompt_length: 512
  max_response_length: 2048

actor_rollout_ref:
  model:
    path: Qwen/Qwen2.5-7B-Instruct
  actor:
    use_kl_loss: true
    kl_loss_coef: 0.001
    ppo_mini_batch_size: 64
  rollout:
    name: vllm
    n: 8  # 每个 prompt 的采样数
    temperature: 0.7
    top_p: 0.95

trainer:
  total_epochs: 3
  n_gpus_per_node: 8
  save_freq: 100
```

### 步骤 4：启动训练

```bash
python3 -m verl.trainer.main_ppo \
    --config-path config \
    --config-name grpo_math \
    trainer.experiment_name=grpo_math_qwen7b
```

### 步骤 5：监控和验证
- [ ] 检查 WandB/TensorBoard 的损失曲线
- [ ] 验证奖励是否随步数增加
- [ ] 在留出的测试集上运行评估

---

## 工作流 2：使用 Critic 模型的 PPO

当需要基于价值的优势估计（GAE）时使用此工作流。

### 与 GRPO 的主要区别
- 需要独立的 critic 模型
- 使用广义优势估计（GAE）
- 更适合密集奖励任务

### 配置

```yaml
algorithm:
  adv_estimator: gae  # 使用 GAE 而非 GRPO
  gamma: 0.99
  lam: 0.95

critic:
  model:
    path: Qwen/Qwen2.5-7B-Instruct  # 可以与 actor 相同或不同
  ppo_mini_batch_size: 64

actor_rollout_ref:
  actor:
    use_kl_loss: true
    kl_loss_coef: 0.02
    clip_ratio: 0.2  # PPO 裁剪
```

### 使用 Critic 启动

```bash
python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=gae \
    critic.model.path=Qwen/Qwen2.5-7B-Instruct \
    trainer.n_gpus_per_node=8
```

---

## 工作流 3：使用 Megatron 进行大规模训练

此工作流适用于参数量 >70B 的模型或需要专家并行的场景。

### 前置条件
- [ ] 安装 Megatron-LM 桥接：`pip install mbridge`
- [ ] 将模型转换为 Megatron 格式
- [ ] 拥有 NVLink/InfiniBand 的多节点集群

### 70B+ 模型配置

```yaml
actor_rollout_ref:
  model:
    path: /path/to/megatron/checkpoint
    backend: megatron
  actor:
    strategy: megatron
    tensor_model_parallel_size: 8
    pipeline_model_parallel_size: 2
  rollout:
    name: vllm
    tensor_parallel_size: 8
```

### 启动多节点训练

```bash
# 在头节点上
ray start --head --port=6379

# 在工作节点上
ray start --address='head_ip:6379'

# 启动训练
python3 -m verl.trainer.main_ppo \
    trainer.nnodes=4 \
    trainer.n_gpus_per_node=8
```

---

## 配置参考

### 算法选择

| 算法 | `adv_estimator` | 使用场景 |
|-----------|-----------------|----------|
| GRPO | `grpo` | 无 Critic，数学/推理 |
| PPO/GAE | `gae` | 密集奖励，价值估计 |
| REINFORCE++ | `reinforce_plus_plus` | 方差缩减 |
| RLOO | `rloo` | 留一基线 |
| ReMax | `remax` | 最大奖励基线 |
| OPO | `opo` | 最优策略优化 |

### 关键参数

```yaml
# Rollout 参数
actor_rollout_ref.rollout.n: 8              # 每个 prompt 的采样数
actor_rollout_ref.rollout.temperature: 0.7  # 采样温度
actor_rollout_ref.rollout.top_p: 0.95       # 核采样

# 训练参数
actor_rollout_ref.actor.lr: 1e-6            # 学习率
actor_rollout_ref.actor.ppo_mini_batch_size: 64
actor_rollout_ref.actor.clip_ratio: 0.2     # PPO 裁剪范围

# KL 控制
actor_rollout_ref.actor.use_kl_loss: true
actor_rollout_ref.actor.kl_loss_coef: 0.001
algorithm.kl_ctrl.target_kl: 0.1            # 用于自适应 KL 控制
```

---

## 常见问题与解决方案

### 问题：Rollout 期间 OOM

**症状**：生成阶段 CUDA 内存不足

**解决方案**：
```yaml
# 减小批次大小
actor_rollout_ref.rollout.log_prob_micro_batch_size: 4

# 启用梯度检查点
actor_rollout_ref.model.enable_gradient_checkpointing: true

# 使用 FSDP2 配合 CPU 卸载
actor_rollout_ref.actor.strategy: fsdp2
actor_rollout_ref.actor.fsdp_config.offload_policy: true
```

### 问题：训练不稳定

**症状**：损失尖峰、奖励崩溃

**解决方案**：
```yaml
# 降低学习率
actor_rollout_ref.actor.lr: 5e-7

# 增加 KL 惩罚
actor_rollout_ref.actor.kl_loss_coef: 0.01

# 启用梯度裁剪
actor_rollout_ref.actor.max_grad_norm: 1.0
```

### 问题：权重同步缓慢

**症状**：rollout 和训练之间长时间暂停

**解决方案**：
```bash
# 使用 FSDP2 进行更快的重分片
actor_rollout_ref.actor.strategy=fsdp2

# 启用异步权重传输
trainer.async_weight_update=true
```

### 问题：vLLM 版本不匹配

**症状**：导入错误或生成失败

**解决方案**：使用兼容版本：
```bash
pip install vllm>=0.8.5,<=0.12.0
# 避免 vLLM 0.7.x（已知存在 bug）
```

---

## 高级主题

### 多轮工具调用

有关带有工具使用的智能体工作流，请参阅 [references/multi-turn.md](references/multi-turn.md)。

### 视觉语言模型

```yaml
actor_rollout_ref:
  model:
    path: Qwen/Qwen2.5-VL-7B-Instruct
  rollout:
    name: vllm
    enable_vision: true
```

### LoRA 训练

```yaml
actor_rollout_ref:
  actor:
    lora:
      enabled: true
      r: 16
      alpha: 32
      target_modules: ["q_proj", "v_proj"]
```

---

## 资源

- **文档**：https://verl.readthedocs.io/
- **论文**：https://arxiv.org/abs/2409.19256
- **GitHub**：https://github.com/volcengine/verl
- **配方**：https://github.com/verl-project/verl-recipe（DAPO、GSPO 等）
- **社区**：verl-project Slack

