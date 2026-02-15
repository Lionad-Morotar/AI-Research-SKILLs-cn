---
name: simpo-training
description: 大语言模型对齐的简单偏好优化方法。DPO 的无参考模型替代方案，性能更优（在 AlpacaEval 2.0 上提升 6.4 分）。无需参考模型，比 DPO 更高效。当需要比 DPO/PPO 更简单、更快速的训练时，用于偏好对齐。
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [Post-Training, SimPO, Preference Optimization, Alignment, DPO Alternative, Reference-Free, LLM Alignment, Efficient Training]
dependencies: [torch, transformers, datasets, trl, accelerate]
---

# SimPO - 简单偏好优化

## 快速开始

SimPO 是一种无参考模型的偏好优化方法，无需参考模型即可超越 DPO 性能。

**安装**:
```bash
# 创建环境
conda create -n simpo python=3.10 && conda activate simpo

# 安装 PyTorch 2.2.2
# 访问: https://pytorch.org/get-started/locally/

# 安装 alignment-handbook
git clone https://github.com/huggingface/alignment-handbook.git
cd alignment-handbook
python -m pip install .

# 安装 Flash Attention 2
python -m pip install flash-attn --no-build-isolation
```

**训练** (Mistral 7B):
```bash
ACCELERATE_LOG_LEVEL=info accelerate launch \
  --config_file accelerate_configs/deepspeed_zero3.yaml \
  scripts/run_simpo.py \
  training_configs/mistral-7b-base-simpo.yaml
```

## 常用工作流

### 工作流 1：从基础模型训练 (Mistral 7B)

**配置** (`mistral-7b-base-simpo.yaml`):
```yaml
# 模型
model_name_or_path: mistralai/Mistral-7B-v0.1
torch_dtype: bfloat16

# 数据集
dataset_mixer:
  HuggingFaceH4/ultrafeedback_binarized: 1.0
dataset_splits:
  - train_prefs
  - test_prefs

# SimPO 超参数
beta: 2.0                  # 奖励缩放 (2.0-10.0)
gamma_beta_ratio: 0.5       # 目标边际 (0-1)
loss_type: sigmoid          # sigmoid 或 hinge
sft_weight: 0.0             # 可选的 SFT 正则化

# 训练
learning_rate: 5e-7         # 关键：3e-7 到 1e-6
num_train_epochs: 1
per_device_train_batch_size: 1
gradient_accumulation_steps: 8

# 输出
output_dir: ./outputs/mistral-7b-simpo
```

**启动训练**:
```bash
accelerate launch --config_file accelerate_configs/deepspeed_zero3.yaml \
  scripts/run_simpo.py training_configs/mistral-7b-base-simpo.yaml
```

### 工作流 2：微调指令模型 (Llama 3 8B)

**配置** (`llama3-8b-instruct-simpo.yaml`):
```yaml
model_name_or_path: meta-llama/Meta-Llama-3-8B-Instruct

dataset_mixer:
  argilla/ultrafeedback-binarized-preferences-cleaned: 1.0

beta: 2.5
gamma_beta_ratio: 0.5
learning_rate: 5e-7
sft_weight: 0.1             # 添加 SFT 损失以保持能力

num_train_epochs: 1
per_device_train_batch_size: 2
gradient_accumulation_steps: 4
output_dir: ./outputs/llama3-8b-simpo
```

**启动**:
```bash
accelerate launch --config_file accelerate_configs/deepspeed_zero3.yaml \
  scripts/run_simpo.py training_configs/llama3-8b-instruct-simpo.yaml
```

### 工作流 3：推理密集型任务（较低学习率）

**用于数学/代码任务**:
```yaml
model_name_or_path: deepseek-ai/deepseek-math-7b-base

dataset_mixer:
  argilla/distilabel-math-preference-dpo: 1.0

beta: 5.0                   # 更高的值以获得更强的信号
gamma_beta_ratio: 0.7       # 更大的边际
learning_rate: 3e-7         # 推理任务使用较低学习率
sft_weight: 0.0

num_train_epochs: 1
per_device_train_batch_size: 1
gradient_accumulation_steps: 16
```

## 何时使用与替代方案

**使用 SimPO 的场景**:
- 需要比 DPO 更简单的训练（无需参考模型）
- 拥有偏好数据（chosen/rejected 对）
- 需要比 DPO 更好的性能
- 计算资源有限
- 单节点训练足够

**算法选择**:
- **SimPO**: 最简单，性能最好，无需参考模型
- **DPO**: 需要参考模型基线，更保守
- **PPO**: 最大化控制，需要奖励模型，设置复杂
- **GRPO**: 内存高效的 RL，无需 critic

**使用替代方案**:
- **OpenRLHF**: 多节点分布式训练，PPO/GRPO
- **TRL**: 需要在同一框架中使用多种方法
- **DPO**: 已建立的基线对比

## 常见问题

**问题：损失发散**

降低学习率:
```yaml
learning_rate: 3e-7  # 从 5e-7 降低
```

降低 beta:
```yaml
beta: 1.0  # 从 2.0 降低
```

**问题：模型遗忘能力**

添加 SFT 正则化:
```yaml
sft_weight: 0.1  # 添加 SFT 损失组件
```

**问题：偏好分离效果差**

增加 beta 和边际:
```yaml
beta: 5.0            # 从 2.0 增加
gamma_beta_ratio: 0.8  # 从 0.5 增加
```

**问题：训练时 OOM**

降低批次大小:
```yaml
per_device_train_batch_size: 1
gradient_accumulation_steps: 16  # 保持有效批次大小
```

启用梯度检查点:
```yaml
gradient_checkpointing: true
```

## 进阶主题

**损失函数**: 参见 [references/loss-functions.md](references/loss-functions.md) 了解 sigmoid 与 hinge 损失、数学公式以及何时使用每种损失。

**超参数调优**: 参见 [references/hyperparameters.md](references/hyperparameters.md) 了解 beta、gamma、学习率选择指南以及针对不同模型大小的建议。

**数据集准备**: 参见 [references/datasets.md](references/datasets.md) 了解偏好数据格式、质量过滤和自定义数据集创建。

## 硬件要求

- **GPU**: 推荐 NVIDIA A100/H100
- **显存**:
  - 7B 模型: 1× A100 40GB (DeepSpeed ZeRO-3)
  - 8B 模型: 2× A100 40GB
  - 70B 模型: 8× A100 80GB
- **单节点**: DeepSpeed ZeRO-3 足够
- **混合精度**: 推荐 BF16

**内存优化**:
- DeepSpeed ZeRO-3（默认配置）
- 梯度检查点
- Flash Attention 2

## 资源

- 论文: https://arxiv.org/abs/2405.14734 (NeurIPS 2024)
- GitHub: https://github.com/princeton-nlp/SimPO
- 模型: https://huggingface.co/princeton-nlp
- Alignment Handbook: https://github.com/huggingface/alignment-handbook



