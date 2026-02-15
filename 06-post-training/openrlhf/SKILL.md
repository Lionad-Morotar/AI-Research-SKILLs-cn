---
name: openrlhf-training
description: 基于 Ray+vLLM 加速的高性能 RLHF 框架。用于大模型（7B-70B+）的 PPO、GRPO、RLOO、DPO 训练。基于 Ray、vLLM、ZeRO-3 构建。比 DeepSpeedChat 快 2 倍，采用分布式架构和 GPU 资源共享。
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [Post-Training, OpenRLHF, RLHF, PPO, GRPO, RLOO, DPO, Ray, vLLM, 分布式训练, 大模型, ZeRO-3]
dependencies: [openrlhf, ray, vllm, torch, transformers, deepspeed]
---

# OpenRLHF - 高性能 RLHF 训练

## 快速开始

OpenRLHF 是一个基于 Ray 的 RLHF 框架，针对分布式训练和 vLLM 推理加速进行了优化。

**安装**:
```bash
# 启动 Docker 容器
docker run --runtime=nvidia -it --rm --shm-size="10g" --cap-add=SYS_ADMIN \
  -v $PWD:/openrlhf nvcr.io/nvidia/pytorch:25.02-py3 bash

# 卸载冲突包
sudo pip uninstall xgboost transformer_engine flash_attn pynvml -y

# 安装 OpenRLHF 和 vLLM
pip install openrlhf[vllm]
```

**PPO 训练**（混合引擎）:
```bash
ray start --head --node-ip-address 0.0.0.0 --num-gpus 8

ray job submit --address="http://127.0.0.1:8265" \
  --runtime-env-json='{"working_dir": "/openrlhf"}' \
  -- python3 -m openrlhf.cli.train_ppo_ray \
  --ref_num_nodes 1 --ref_num_gpus_per_node 8 \
  --reward_num_nodes 1 --reward_num_gpus_per_node 8 \
  --critic_num_nodes 1 --critic_num_gpus_per_node 8 \
  --actor_num_nodes 1 --actor_num_gpus_per_node 8 \
  --vllm_num_engines 4 --vllm_tensor_parallel_size 2 \
  --colocate_all_models \
  --vllm_gpu_memory_utilization 0.5 \
  --pretrain OpenRLHF/Llama-3-8b-sft-mixture \
  --reward_pretrain OpenRLHF/Llama-3-8b-rm-700k \
  --save_path ./output/llama3-8b-rlhf \
  --micro_train_batch_size 8 --train_batch_size 128 \
  --micro_rollout_batch_size 16 --rollout_batch_size 1024 \
  --max_epochs 1 --prompt_max_len 1024 --generate_max_len 1024 \
  --zero_stage 3 --bf16 \
  --actor_learning_rate 5e-7 --critic_learning_rate 9e-6 \
  --init_kl_coef 0.01 --normalize_reward \
  --gradient_checkpointing --packing_samples \
  --vllm_enable_sleep --deepspeed_enable_sleep
```

**GRPO 训练**（组归一化策略优化）:
```bash
# 与 PPO 命令相同，但添加：
--advantage_estimator group_norm
```

## 常见工作流

### 工作流 1: 完整 RLHF 流程（SFT → 奖励模型 → PPO）

**步骤 1: 训练奖励模型**（DPO）:
```bash
deepspeed --module openrlhf.cli.train_rm \
  --save_path ./output/llama3-8b-rm \
  --save_steps -1 --logging_steps 1 \
  --eval_steps -1 --train_batch_size 256 \
  --micro_train_batch_size 1 --pretrain meta-llama/Meta-Llama-3-8B \
  --bf16 --max_epochs 1 --max_len 8192 \
  --zero_stage 3 --learning_rate 9e-6 \
  --dataset OpenRLHF/preference_dataset_mixture2_and_safe_pku \
  --apply_chat_template --chosen_key chosen \
  --rejected_key rejected --flash_attn --gradient_checkpointing
```

**步骤 2: PPO 训练**:
```bash
ray start --head --node-ip-address 0.0.0.0 --num-gpus 8

ray job submit --address="http://127.0.0.1:8265" \
  -- python3 -m openrlhf.cli.train_ppo_ray \
  --ref_num_nodes 1 --ref_num_gpus_per_node 8 \
  --reward_num_nodes 1 --reward_num_gpus_per_node 8 \
  --critic_num_nodes 1 --critic_num_gpus_per_node 8 \
  --actor_num_nodes 1 --actor_num_gpus_per_node 8 \
  --vllm_num_engines 4 --vllm_tensor_parallel_size 2 \
  --colocate_all_models \
  --pretrain OpenRLHF/Llama-3-8b-sft-mixture \
  --reward_pretrain ./output/llama3-8b-rm \
  --save_path ./output/llama3-8b-ppo \
  --micro_train_batch_size 8 --train_batch_size 128 \
  --micro_rollout_batch_size 16 --rollout_batch_size 1024 \
  --max_epochs 1 --prompt_max_len 1024 --generate_max_len 1024 \
  --zero_stage 3 --bf16 \
  --actor_learning_rate 5e-7 --critic_learning_rate 9e-6 \
  --init_kl_coef 0.01 --normalize_reward \
  --vllm_enable_sleep --deepspeed_enable_sleep
```

### 工作流 2: GRPO 训练（无需 critic 模型）

PPO 的内存高效替代方案:

```bash
ray job submit --address="http://127.0.0.1:8265" \
  -- python3 -m openrlhf.cli.train_ppo_ray \
  --advantage_estimator group_norm \
  --ref_num_nodes 1 --ref_num_gpus_per_node 8 \
  --reward_num_nodes 1 --reward_num_gpus_per_node 8 \
  --actor_num_nodes 1 --actor_num_gpus_per_node 8 \
  --vllm_num_engines 4 --vllm_tensor_parallel_size 2 \
  --colocate_all_models \
  --pretrain OpenRLHF/Llama-3-8b-sft-mixture \
  --reward_pretrain OpenRLHF/Llama-3-8b-rm-700k \
  --save_path ./output/llama3-8b-grpo \
  --micro_train_batch_size 8 --train_batch_size 128 \
  --micro_rollout_batch_size 16 --rollout_batch_size 1024 \
  --max_epochs 1 --bf16 \
  --actor_learning_rate 5e-7 \
  --init_kl_coef 0.01 --use_kl_loss --kl_estimator k3 \
  --normalize_reward --no_advantage_std_norm
```

**GRPO 关键参数**:
- `--advantage_estimator group_norm` - 启用 GRPO
- `--use_kl_loss` - 来自 GRPO 论文的 KL 损失
- `--kl_estimator k3` - 损失函数（k2 ≈ k1）
- `--no_advantage_std_norm` - 禁用标准差归一化

### 工作流 3: DPO 训练（偏好优化）

无需奖励模型的更简单替代方案:

```bash
deepspeed --module openrlhf.cli.train_dpo \
  --save_path ./output/llama3-8b-dpo \
  --save_steps -1 --logging_steps 1 \
  --eval_steps -1 --train_batch_size 256 \
  --micro_train_batch_size 2 --pretrain meta-llama/Meta-Llama-3-8B \
  --bf16 --max_epochs 1 --max_len 8192 \
  --zero_stage 3 --learning_rate 5e-7 --beta 0.1 \
  --dataset OpenRLHF/preference_dataset_mixture2_and_safe_pku \
  --apply_chat_template --chosen_key chosen \
  --rejected_key rejected --flash_attn --gradient_checkpointing
```

## 何时使用及替代方案

**使用 OpenRLHF 的场景**:
- 使用 RL 训练大模型（7B-70B+）
- 需要 vLLM 推理加速
- 需要基于 Ray 的分布式架构
- 拥有多节点 GPU 集群
- 需要在同一框架中使用 PPO/GRPO/RLOO/DPO

**算法选择**:
- **PPO**: 最大控制力，最适合复杂奖励
- **GRPO**: 内存高效，无需 critic
- **RLOO**: 修改版 PPO，支持逐 token KL
- **REINFORCE++**: 比 GRPO 更稳定，比 PPO 更快
- **DPO**: 最简单，无需奖励模型

**替代方案**:
- **TRL**: 单节点训练，API 更简单
- **veRL**: 字节跳动的框架，支持 671B 模型
- **DeepSpeedChat**: 与 DeepSpeed 生态系统集成

## 常见问题

**问题: 大模型 GPU 显存溢出（OOM）**

禁用模型共存:
```bash
# 移除 --colocate_all_models 标志
# 为每个模型分配独立的 GPU
--actor_num_gpus_per_node 8 \
--critic_num_gpus_per_node 8 \
--reward_num_gpus_per_node 8 \
--ref_num_gpus_per_node 8
```

**问题: DeepSpeed GPU 索引越界**

设置环境变量:
```bash
export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1
```

**问题: 训练不稳定**

使用混合引擎而非异步模式:
```bash
--colocate_all_models \
--vllm_enable_sleep \
--deepspeed_enable_sleep
```

调整 KL 系数:
```bash
--init_kl_coef 0.05  # 从 0.01 增加
```

**问题: PPO 期间生成速度慢**

启用 vLLM 加速:
```bash
--vllm_num_engines 4 \
--vllm_tensor_parallel_size 2 \
--vllm_gpu_memory_utilization 0.5
```

## 高级主题

**混合引擎 GPU 共享**: 详见 [references/hybrid-engine.md](references/hybrid-engine.md) 了解 vLLM 睡眠模式、DeepSpeed 睡眠模式和最佳节点分配。

**算法对比**: 详见 [references/algorithm-comparison.md](references/algorithm-comparison.md) 了解 PPO vs GRPO vs RLOO vs REINFORCE++ 基准测试和超参数。

**多节点配置**: 详见 [references/multi-node-training.md](references/multi-node-training.md) 了解 Ray 集群配置和容错机制。

**自定义奖励函数**: 详见 [references/custom-rewards.md](references/custom-rewards.md) 了解强化微调和智能体 RLHF。

## 硬件要求

- **GPU**: 推荐 NVIDIA A100/H100
- **显存**:
  - 7B 模型: 8× A100 40GB（混合引擎）
  - 70B 模型: 48× A100 80GB（vLLM:Actor:Critic = 1:1:1）
- **多节点**: 推荐使用 InfiniBand 的 Ray 集群
- **Docker**: NVIDIA PyTorch 容器 25.02+

**性能**:
- 比 DeepSpeedChat 快 2 倍
- vLLM 推理加速
- 混合引擎最小化 GPU 空闲时间

## 资源

- 文档: https://github.com/OpenRLHF/OpenRLHF
- 论文: https://arxiv.org/abs/2405.11143
- 示例: https://github.com/OpenRLHF/OpenRLHF/tree/main/examples
- Discord: 社区支持



