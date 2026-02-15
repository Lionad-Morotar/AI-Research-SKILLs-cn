# 多节点训练

使用 OpenRLHF 在多台机器上进行分布式 Ray 集群训练的完整指南。

## 概述

OpenRLHF 使用 Ray 进行分布式调度，允许 Actor、Critic、Reward 和 Reference 模型跨越多个节点。通过检查点和自动任务重调度支持容错。

## Ray 集群设置

### 1. 启动头节点（主节点）

**在 Docker 容器中**：
```bash
# 在主节点上启动容器
docker run --runtime=nvidia -it --rm --shm-size="10g" \
  --cap-add=SYS_ADMIN -v $PWD:/openrlhf \
  nvcr.io/nvidia/pytorch:25.02-py3 bash

# 启动 Ray 头节点
ray start --head --node-ip-address 0.0.0.0 --num-gpus 8
```

**输出**：
```
Ray runtime started.
Dashboard: http://0.0.0.0:8265
```

### 2. 连接工作节点

**在每个工作机器上**：
```bash
# 启动容器
docker run --runtime=nvidia -it --rm --shm-size="10g" \
  --cap-add=SYS_ADMIN -v $PWD:/openrlhf \
  nvcr.io/nvidia/pytorch:25.02-py3 bash

# 连接到头节点
ray start --address {MASTER-NODE-IP}:6379 --num-gpus 8
```

**将 `{MASTER-NODE-IP}`** 替换为头节点的 IP 地址。

### 3. 验证集群

```bash
# 在头节点上
ray status
```

**输出**：
```
Nodes: 4
  - 1 head node (8 GPUs)
  - 3 worker nodes (8 GPUs each)
Total GPUs: 32
```

## 分布式训练配置

### 多节点 PPO 训练

**4 节点集群（32 GPU）** - 70B 模型：
```bash
ray job submit --address="http://127.0.0.1:8265" \
  --runtime-env-json='{"working_dir": "/openrlhf"}' \
  -- python3 -m openrlhf.cli.train_ppo_ray \
  --ref_num_nodes 1 --ref_num_gpus_per_node 8 \
  --reward_num_nodes 1 --reward_num_gpus_per_node 8 \
  --critic_num_nodes 1 --critic_num_gpus_per_node 8 \
  --actor_num_nodes 1 --actor_num_gpus_per_node 8 \
  --vllm_num_engines 2 --vllm_tensor_parallel_size 4 \
  --pretrain meta-llama/Llama-2-70b-hf \
  --reward_pretrain ./reward-model-70b \
  --save_path ./output/llama-70b-ppo \
  --ckpt_path ./checkpoints/llama-70b-ppo \
  --save_steps 100 --logging_steps 1 \
  --micro_train_batch_size 2 --train_batch_size 128 \
  --micro_rollout_batch_size 4 --rollout_batch_size 1024 \
  --max_epochs 1 --prompt_max_len 1024 --generate_max_len 1024 \
  --zero_stage 3 --bf16 \
  --actor_learning_rate 5e-7 --critic_learning_rate 9e-6 \
  --init_kl_coef 0.01 --normalize_reward \
  --gradient_checkpointing --flash_attn
```

**GPU 分配**：
- **节点 1**：Reference 模型（8 GPU）
- **节点 2**：Reward 模型（8 GPU）
- **节点 3**：Critic 模型（8 GPU）
- **节点 4**：Actor 模型（8 GPU）

### 模型分布参数

**每个模型的配置**：
```bash
# Actor 模型
--actor_num_nodes 2           # actor 使用 2 个节点
--actor_num_gpus_per_node 8   # 每节点 8 GPU = 共 16 GPU

# Critic 模型
--critic_num_nodes 1
--critic_num_gpus_per_node 8

# Reward 模型
--reward_num_nodes 1
--reward_num_gpus_per_node 8

# Reference 模型
--ref_num_nodes 1
--ref_num_gpus_per_node 8
```

### 混合引擎（模型共存）

**跨模型共享 GPU**：
```bash
# 将所有模型共存于同一 GPU
--colocate_all_models

# 或共存特定模型对
--colocate_actor_ref       # Actor + Reference
--colocate_critic_reward   # Critic + Reward
```

**示例（2 节点，16 GPU）**：
```bash
ray job submit --address="http://127.0.0.1:8265" \
  -- python3 -m openrlhf.cli.train_ppo_ray \
  --colocate_all_models \
  --vllm_enable_sleep --deepspeed_enable_sleep \
  --actor_num_nodes 2 --actor_num_gpus_per_node 8 \
  --critic_num_nodes 0 --critic_num_gpus_per_node 0 \
  --reward_num_nodes 0 --reward_num_gpus_per_node 0 \
  --ref_num_nodes 0 --ref_num_gpus_per_node 0 \
  --vllm_num_engines 4 --vllm_tensor_parallel_size 4 \
  # ... 其他参数
```

**结果**：所有模型通过休眠/唤醒周期共享 16 GPU。

## vLLM 配置

### 张量并行

**每个引擎多 GPU**：
```bash
--vllm_num_engines 4           # 4 个引擎
--vllm_tensor_parallel_size 4  # 每个 4 GPU = 共 16 GPU
```

### GPU 内存管理

```bash
--vllm_gpu_memory_utilization 0.5  # vLLM 使用 50% GPU
```

**计算**：
- A100 80GB × 0.5 = 40GB 用于 vLLM
- 剩余 40GB 用于其他模型（如果共存）

## 检查点

### 启用检查点

**基本检查点**：
```bash
--save_path ./output/model           # 最终保存路径
--ckpt_path ./checkpoints/model      # 检查点目录
--save_steps 100                     # 每 100 步保存
--save_value_network                 # 同时保存 critic
```

**HuggingFace 格式**：
```bash
--save_hf_ckpt  # 保存为 HuggingFace 模型（更易加载）
```

**DeepSpeed 通用检查点**：
```bash
--use_ds_universal_ckpt  # 跨 ZeRO 阶段兼容
```

### 检查点内容

**保存的状态**：
```python
{
    "global_step": 1000,
    "episode": 10,
    "data_loader_state_dict": {...},
    "actor_model": {...},        # DeepSpeed checkpoint
    "critic_model": {...}        # 如果指定 --save_value_network
}
```

**创建的文件**：
```
checkpoints/llama-70b-ppo/
├── global_step_1000/
│   ├── actor/
│   │   ├── mp_rank_00_model_states.pt
│   │   ├── zero_pp_rank_0_mp_rank_00optim_states.pt
│   │   └── ...
│   └── critic/ (如果指定 --save_value_network)
│       └── ...
└── hf_ckpt/ (如果指定 --save_hf_ckpt)
    ├── config.json
    ├── pytorch_model.bin
    └── ...
```

### 恢复训练

**从检查点恢复**：
```bash
ray job submit --address="http://127.0.0.1:8265" \
  -- python3 -m openrlhf.cli.train_ppo_ray \
  --load_checkpoint                         # 启用恢复
  --ckpt_path ./checkpoints/llama-70b-ppo   # 检查点目录
  # ... 其他参数（必须与原始匹配）
```

**恢复逻辑**：
1. `PPOTrainer.fit()` 检查现有检查点
2. 从 `ckpt_path` 加载最新检查点
3. 恢复 `global_step`、`episode`、dataloader 状态
4. 从该点继续训练

## 容错

### 自动任务重调度

**Ray 内置容错**：
- 如果工作节点失败 → Ray 在可用节点上重新调度任务
- 需要剩余节点有足够资源
- 可能需要重新初始化某些组件

### DeepSpeed 休眠模式保护

**防止 OOM 相关故障**：
```bash
--deepspeed_enable_sleep  # 不训练时卸载到 CPU
```

**休眠/唤醒周期**：
1. 训练后模型卸载到 CPU
2. 释放 GPU 内存供其他组件使用
3. 下一次训练步骤前从 CPU 重新加载
4. 通过 Ray 屏障同步

**OOM 预防**：
- 模型不竞争 GPU 内存
- 顺序加载防止并发 OOM
- 屏障确保同步

### 基于检查点的恢复

**从灾难性故障中恢复**：
1. 训练中断（节点崩溃、OOM 等）
2. 重启 Ray 集群
3. 使用 `--load_checkpoint` 恢复
4. 训练从上次保存的步骤继续

**最佳实践**：
```bash
--save_steps 100  # 频繁检查点（每 100 步）
```

## 监控

### Ray 仪表板

**访问仪表板**：
```
http://{HEAD-NODE-IP}:8265
```

**监控内容**：
- 节点状态（活跃、空闲、失败）
- 每个节点的 GPU 利用率
- 任务调度（哪些模型在哪些节点上）
- 资源使用（内存、CPU、GPU）

### Weights & Biases 集成

**启用 W&B 日志**：
```bash
--use_wandb {your-wandb-token}
--wandb_org your-org
--wandb_project llama-70b-ppo
```

**记录的指标**：
- 每步训练损失
- 奖励分数
- KL 散度
- 每个节点的 GPU 利用率

## 性能优化

### 多节点 InfiniBand

**对于有 InfiniBand 的节点**：
```bash
# 在启动 Ray 前设置环境变量
export NCCL_IB_HCA=mlx5_0  # InfiniBand 设备
export NCCL_SOCKET_IFNAME=ib0
export NCCL_IB_DISABLE=0

ray start --head --node-ip-address 0.0.0.0 --num-gpus 8
```

**性能提升**：多节点通信速度提升 2-3 倍

### 梯度检查点

**减少内存，支持更大模型**：
```bash
--gradient_checkpointing  # 以计算换内存
```

### Flash Attention 2

**更快的注意力计算，更低内存**：
```bash
--flash_attn  # 需要安装 FlashAttention
```

### 样本打包

**提高 GPU 利用率**：
```bash
--packing_samples  # 每批次打包多个样本
```

## 故障排除

### Ray 连接问题

**症状**：工作节点无法连接到头节点

**解决方案**：检查防火墙/网络
```bash
# 在头节点上，确保端口开放
# 默认端口：6379 (Redis)、8265 (Dashboard)、10001-10100 (workers)

# 从工作节点测试连接
telnet {HEAD-NODE-IP} 6379
```

### 训练期间节点故障

**症状**：Ray 报告节点故障

**解决方案 1** - 从检查点恢复：
```bash
# 修复故障节点或从集群中移除
ray stop  # 在故障节点上
# 然后使用 --load_checkpoint 恢复训练
```

**解决方案 2** - 调整资源：
```bash
# 如果某些节点失败，减少节点数
--actor_num_nodes 1  # 原为 2
```

### 多节点 OOM

**症状**：尽管有多节点设置仍然 OOM

**解决方案 1** - 减小批次大小：
```bash
--micro_train_batch_size 1  # 从 2 减小
--micro_rollout_batch_size 2  # 从 4 减小
```

**解决方案 2** - 启用休眠模式：
```bash
--vllm_enable_sleep
--deepspeed_enable_sleep
```

**解决方案 3** - 提高 ZeRO 阶段：
```bash
--zero_stage 3  # 最大分片
```

### 检查点加载失败

**症状**：恢复时出现 `FileNotFoundError`

**检查检查点路径**：
```bash
ls -la ./checkpoints/llama-70b-ppo/
# 验证 global_step_* 目录存在
```

**解决方案**：确保 `--ckpt_path` 与保存位置匹配
```bash
--ckpt_path ./checkpoints/llama-70b-ppo  # 与保存时相同
```

## 完整多节点示例

### 8 节点集群（64 GPU）- 70B 模型

**头节点（节点 1）**：
```bash
ray start --head --node-ip-address 10.0.0.1 --num-gpus 8
```

**工作节点（节点 2-8）**：
```bash
ray start --address 10.0.0.1:6379 --num-gpus 8
```

**提交任务**：
```bash
ray job submit --address="http://10.0.0.1:8265" \
  --runtime-env-json='{"working_dir": "/openrlhf"}' \
  -- python3 -m openrlhf.cli.train_ppo_ray \
  --ref_num_nodes 2 --ref_num_gpus_per_node 8 \
  --reward_num_nodes 2 --reward_num_gpus_per_node 8 \
  --critic_num_nodes 2 --critic_num_gpus_per_node 8 \
  --actor_num_nodes 2 --actor_num_gpus_per_node 8 \
  --vllm_num_engines 4 --vllm_tensor_parallel_size 4 \
  --pretrain meta-llama/Llama-2-70b-hf \
  --reward_pretrain ./reward-70b \
  --save_path ./output/llama-70b-ppo \
  --ckpt_path ./checkpoints/llama-70b-ppo \
  --save_steps 100 --save_hf_ckpt \
  --micro_train_batch_size 1 --train_batch_size 128 \
  --micro_rollout_batch_size 2 --rollout_batch_size 1024 \
  --max_epochs 1 --bf16 --zero_stage 3 \
  --actor_learning_rate 5e-7 --critic_learning_rate 9e-6 \
  --gradient_checkpointing --flash_attn --packing_samples \
  --use_wandb {token} --wandb_project llama-70b-ppo
```

**GPU 分配**：
- Reference：16 GPU（2 节点 × 8）
- Reward：16 GPU（2 节点 × 8）
- Critic：16 GPU（2 节点 × 8）
- Actor：16 GPU（2 节点 × 8）
- **总计**：64 GPU

## 参考资料

- Ray Docs: https://docs.ray.io/
- OpenRLHF: https://github.com/OpenRLHF/OpenRLHF
- DeepSpeed ZeRO: https://www.deepspeed.ai/tutorials/zero/
