# 混合引擎架构

OpenRLHF GPU 资源共享系统的完整指南，用于在 RLHF 训练期间最大化资源利用率。

## 概述

混合引擎允许 Actor、Critic、Reward、Reference 模型和 vLLM 引擎共享 GPU 资源，通过动态睡眠/唤醒周期最小化空闲时间并最大化 GPU 利用率。

## 架构

### 核心组件

**启用混合引擎**：
```bash
--colocate_all_models  # 启用所有模型间的 GPU 共享
```

**共享 GPU 的组件**：
1. **Actor 模型** - 正在训练的策略
2. **Critic 模型** - PPO 的价值函数
3. **Reward 模型** - 对完成结果进行评分
4. **Reference 模型** - KL 惩罚基准
5. **vLLM 引擎** - 快速推理生成

### GPU 分配策略

**最优比例**（vLLM : Actor : Critic = 1:1:1）：
```bash
# 在 48× A100 GPU 上运行 70B 模型
--vllm_num_engines 4          # 共 16 个 GPU
--vllm_tensor_parallel_size 4  # 每个引擎 4 个 GPU
--actor_num_nodes 1            # 16 个 GPU
--actor_num_gpus_per_node 16
--critic_num_nodes 1           # 16 个 GPU
--critic_num_gpus_per_node 16
```

**约束条件**：`actor_num_nodes * actor_num_gpus_per_node == vllm_num_engines * vllm_tensor_parallel_size`

## vLLM 睡眠模式

### 工作原理

**启用 vLLM 睡眠**：
```bash
--vllm_enable_sleep
```

**睡眠/唤醒周期**：
1. **唤醒** - 生成前：将 vLLM 引擎加载到 GPU
2. **生成** - 采样：vLLM 执行推理
3. **睡眠** - 生成后：将 vLLM 引擎卸载到 CPU

**实现方式**：
```python
# 在 SamplesGenerator.generate_samples() 中
batch_vllm_engine_call(self.vllm_engines, "wake_up")  # GPU ← CPU
# ... 生成采样 ...
batch_vllm_engine_call(self.vllm_engines, "sleep")    # CPU ← GPU
```

**使用场景**：
- PPO rollout 期间的样本生成
- 从 actor 到 vLLM 的初始权重同步
- 评估阶段

### 内存管理

**控制 GPU 内存**：
```bash
--vllm_gpu_memory_utilization 0.5  # 为 vLLM 使用 50% 的 GPU
```

**示例**：
- A100 80GB × 0.5 = 40GB 用于 vLLM
- 剩余 40GB 用于其他模型（当共存时）

## DeepSpeed 睡眠模式

### 工作原理

**启用 DeepSpeed 睡眠**：
```bash
--deepspeed_enable_sleep
```

**睡眠/唤醒周期**：
1. **重新加载状态** - 训练前：将模型从 CPU → GPU
2. **训练** - 模型：DeepSpeed 执行优化
3. **卸载状态** - 训练后：将模型从 GPU → CPU

**实现方式**：
```python
# 在 PPOTrainer.ppo_train() 中
# 对于 actor 模型
self.actor.reload_states()      # GPU ← CPU
# ... 训练循环 ...
self.actor.offload_states()     # CPU ← GPU

# 对于 critic 模型
self.critic.reload_states()     # GPU ← CPU
# ... 训练循环 ...
self.critic.offload_states()    # CPU ← GPU
```

**同步机制**：
- Ray 屏障确保模型不会同时重新加载
- 防止并发 GPU 内存使用导致 OOM

### 初始卸载

**Actor 卸载**（初始化后）：
```python
if args.deepspeed_enable_sleep:
    self.actor.offload_states()  # 在 CPU 中启动
```

## OOM 预防策略

### 1. 内存利用率控制

**限制 vLLM 内存**：
```bash
--vllm_gpu_memory_utilization 0.5  # 保守
--vllm_gpu_memory_utilization 0.7  # 激进
```

### 2. Ray 屏障同步

**防止同时加载**：
- vLLM 唤醒 → 生成 → 睡眠
- 然后 DeepSpeed 重新加载 → 训练 → 卸载
- 永远不会同时处于 GPU 内存中

### 3. 对大模型禁用共存

**如果发生 OOM**：
```bash
# 移除 --colocate_all_models
# 为每个模型分配独立的 GPU
--actor_num_nodes 1 --actor_num_gpus_per_node 16
--critic_num_nodes 1 --critic_num_gpus_per_node 16
--reward_num_nodes 1 --reward_num_gpus_per_node 16
--ref_num_nodes 1 --ref_num_gpus_per_node 16
```

### 4. ZeRO-3 分片

**内存效率**：
```bash
--zero_stage 3  # 分片参数、梯度和优化器状态
```

与混合引擎结合使用以获得最大效率。

## 完整示例（70B 模型）

### 使用混合引擎（48 个 GPU）

```bash
ray job submit --address="http://127.0.0.1:8265" \
  -- python3 -m openrlhf.cli.train_ppo_ray \
  --colocate_all_models \
  --vllm_enable_sleep \
  --deepspeed_enable_sleep \
  --vllm_num_engines 4 \
  --vllm_tensor_parallel_size 4 \
  --vllm_gpu_memory_utilization 0.5 \
  --actor_num_nodes 1 --actor_num_gpus_per_node 16 \
  --critic_num_nodes 1 --critic_num_gpus_per_node 16 \
  --reward_num_nodes 1 --reward_num_gpus_per_node 8 \
  --ref_num_nodes 1 --ref_num_gpus_per_node 8 \
  --pretrain meta-llama/Llama-2-70b-hf \
  --reward_pretrain ./reward-model-70b \
  --zero_stage 3 --bf16
```

**GPU 分配**：
- vLLM：4 个引擎 × 4 个 GPU = 16 个 GPU
- Actor：16 个 GPU（通过睡眠与 vLLM 共享）
- Critic：16 个 GPU
- Reward：8 个 GPU
- Reference：8 个 GPU
- **总计**：48 个 GPU（16 个高效共享）

### 不使用混合引擎（64 个 GPU）

```bash
ray job submit --address="http://127.0.0.1:8265" \
  -- python3 -m openrlhf.cli.train_ppo_ray \
  --vllm_num_engines 4 \
  --vllm_tensor_parallel_size 4 \
  --actor_num_nodes 1 --actor_num_gpus_per_node 16 \
  --critic_num_nodes 1 --critic_num_gpus_per_node 16 \
  --reward_num_nodes 1 --reward_num_gpus_per_node 16 \
  --ref_num_nodes 1 --ref_num_gpus_per_node 16 \
  --pretrain meta-llama/Llama-2-70b-hf \
  --zero_stage 3 --bf16
```

**GPU 分配**：
- vLLM：16 个 GPU（专用）
- Actor：16 个 GPU（专用）
- Critic：16 个 GPU（专用）
- Reward：16 个 GPU（专用）
- **总计**：64 个 GPU（无共享）

**节省**：混合引擎节省 25% 的 GPU（48 vs 64）

## Ray 放置组

### 自动创建

**当启用 `--colocate_all_models` 时**：
```python
# 为 GPU 共享创建放置组
placement_group = {
    "bundle": [{"GPU": actor_num_gpus_per_node}],  # 共享的 GPU
    "strategy": "PACK"  # 在相同节点上共存
}
```

**资源约束**：
- vLLM 引擎调度在 actor 节点 GPU 上
- DeepSpeed 模型调度在相同 GPU 上
- Ray 确保正确的调度

## 性能优势

**GPU 利用率**：
- **不使用混合引擎**：~60-70%（在生成或训练期间空闲）
- **使用混合引擎**：~90-95%（持续利用）

**成本节省**：
- 减少 25-33% 的 GPU 需求
- 使用混合引擎实现相同的吞吐量

**稳定性**：
- 比异步训练更稳定
- Ray 屏障防止竞争条件

## 故障排除

### 睡眠/唤醒期间 OOM

**症状**：模型唤醒时发生 OOM

**解决方案 1** - 降低 vLLM 内存：
```bash
--vllm_gpu_memory_utilization 0.4  # 从 0.5 降低
```

**解决方案 2** - 禁用共存：
```bash
# 移除 --colocate_all_models
```

### DeepSpeed GPU 索引错误

**症状**：`RuntimeError: Index out of range`

**解决方案**：
```bash
export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1
```

### vLLM 引擎不共享 GPU

**症状**：尽管使用了 `--colocate_all_models`，vLLM 仍使用独立的 GPU

**检查约束条件**：
```bash
# 以下条件必须为真：
actor_num_nodes * actor_num_gpus_per_node == vllm_num_engines * vllm_tensor_parallel_size

# 示例（有效）：
# Actor：1 节点 × 16 GPU = 16
# vLLM：4 引擎 × 4 TP = 16
# ✓ 相等
```

## 参考资料

- OpenRLHF: https://github.com/OpenRLHF/OpenRLHF
- Ray: https://docs.ray.io/en/latest/ray-core/scheduling/placement-group.html
- vLLM: https://docs.vllm.ai/
- DeepSpeed ZeRO: https://www.deepspeed.ai/tutorials/zero/
