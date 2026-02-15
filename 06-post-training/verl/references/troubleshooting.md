# verl 故障排除指南

## 常见问题与解决方案

### OOM（内存不足）问题

#### 问题：Rollout 期间 OOM

**症状**：生成阶段 CUDA 内存不足

**解决方案**：

1. **减少 log prob 批大小**：
```yaml
actor_rollout_ref:
  rollout:
    log_prob_micro_batch_size: 4  # 从 8 减少
```

2. **启用梯度检查点**：
```yaml
actor_rollout_ref:
  actor:
    gradient_checkpointing: true
```

3. **使用 FSDP2 和 CPU 卸载**：
```yaml
actor_rollout_ref:
  actor:
    strategy: fsdp2
    fsdp_config:
      offload_policy: true
```

4. **减少 vLLM 内存利用率**：
```yaml
actor_rollout_ref:
  rollout:
    gpu_memory_utilization: 0.7  # 从 0.9 减少
```

#### 问题：训练期间 OOM

**症状**：反向传播中 CUDA OOM

**解决方案**：

1. **减少批大小**：
```yaml
actor_rollout_ref:
  actor:
    ppo_mini_batch_size: 32  # 从 64 减少
```

2. **使用梯度累积**：
```yaml
actor_rollout_ref:
  actor:
    gradient_accumulation_steps: 4
```

3. **启用混合精度**：
```yaml
actor_rollout_ref:
  actor:
    fsdp_config:
      mixed_precision: bf16
```

### 训练稳定性问题

#### 问题：训练不稳定 / 损失尖峰

**症状**：损失尖峰、奖励崩溃、发散

**解决方案**：

1. **降低学习率**：
```yaml
actor_rollout_ref:
  actor:
    lr: 5e-7  # 从 1e-6 降低
```

2. **增加 KL 惩罚**：
```yaml
actor_rollout_ref:
  actor:
    kl_loss_coef: 0.01  # 从 0.001 增加
```

3. **启用梯度裁剪**：
```yaml
actor_rollout_ref:
  actor:
    max_grad_norm: 1.0
```

4. **使用更小的 PPO 裁剪范围**：
```yaml
actor_rollout_ref:
  actor:
    clip_ratio: 0.1  # 从 0.2 减少
```

#### 问题：策略崩溃（熵降至零）

**症状**：模型输出变得确定性，熵接近零

**解决方案**：

1. **在 rollout 期间增加温度**：
```yaml
actor_rollout_ref:
  rollout:
    temperature: 0.9  # 从 0.7 增加
```

2. **添加熵奖励**：
```yaml
algorithm:
  entropy_coef: 0.01
```

3. **降低 KL 惩罚**：
```yaml
actor_rollout_ref:
  actor:
    kl_loss_coef: 0.0001  # 降低
```

### 权重同步问题

#### 问题：权重同步缓慢

**症状**：rollout 和训练阶段之间长时间暂停

**解决方案**：

1. **使用 FSDP2 进行更快的重分片**：
```yaml
actor_rollout_ref:
  actor:
    strategy: fsdp2
```

2. **启用异步权重传输**：
```yaml
trainer:
  async_weight_update: true
```

3. **减少同步频率**：
```yaml
trainer:
  weight_sync_interval: 2  # 每 2 步同步一次
```

#### 问题：权重同步超时

**症状**：权重同步期间 Ray actor 超时

**解决方案**：

1. **增加 Ray 超时**：
```python
import ray
ray.init(num_gpus=8, timeout=3600)  # 1 小时超时
```

2. **使用同置模式**（如果内存允许）：
```yaml
trainer:
  colocate_actor_ref: true
```

### vLLM 版本问题

#### 问题：vLLM 导入错误或生成失败

**症状**：导入错误、生成挂起、输出不正确

**解决方案**：

1. **使用兼容的 vLLM 版本**：
```bash
pip install vllm>=0.8.2,<=0.12.0
# 避免 vLLM 0.7.x（已知问题）
```

2. **针对 vLLM 0.8.x 问题**：
```yaml
actor_rollout_ref:
  rollout:
    enforce_eager: true  # 禁用 CUDA graphs
```

3. **检查 CUDA 版本兼容性**：
```bash
# vLLM 0.11+ 需要 CUDA 12.1+
nvidia-smi  # 检查 CUDA 版本
```

### Ray 问题

#### 问题：Ray 集群连接失败

**症状**：无法连接到 Ray 集群

**解决方案**：

1. **检查 Ray 头节点**：
```bash
ray status
```

2. **重启 Ray 集群**：
```bash
ray stop
ray start --head --port=6379 --num-gpus=8
```

3. **验证网络连接**：
```bash
ping head_node_ip
```

#### 问题：Ray Actor OOM

**症状**：Ray actors 因 OOM 被终止

**解决方案**：

1. **增加 Ray 对象存储内存**：
```bash
ray start --head --object-store-memory=10000000000  # 10GB
```

2. **启用磁盘溢出**：
```bash
export RAY_object_spilling_config='{"type":"filesystem","params":{"directory_path":"/tmp/ray_spill"}}'
```

### 多节点问题

#### 问题：NCCL 超时

**症状**：多节点上 NCCL 操作超时

**解决方案**：

1. **设置 NCCL 环境变量**：
```bash
export NCCL_DEBUG=INFO
export NCCL_SOCKET_IFNAME=eth0
export NCCL_IB_DISABLE=0  # 如果可用则启用 InfiniBand
```

2. **增加 NCCL 超时**：
```bash
export NCCL_TIMEOUT=1800  # 30 分钟
```

3. **检查网络接口**：
```bash
ifconfig  # 验证正确的接口
```

#### 问题：DeepSpeed GPU 索引越界

**症状**：使用 DeepSpeed 时出现 "GPU index out of range" 错误

**解决方案**：

```bash
export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1
```

### 数据问题

#### 问题：空批次

**症状**：训练收到空批次

**解决方案**：

1. **验证数据格式**：
```python
import pandas as pd
df = pd.read_parquet("train.parquet")
print(df.columns)  # 应包含 'prompt', 'reward_model'
```

2. **检查数据加载**：
```yaml
data:
  train_files: /absolute/path/to/train.parquet  # 使用绝对路径
```

#### 问题：分词错误

**症状**：分词器错误、序列长度不匹配

**解决方案**：

1. **设置填充 token**：
```python
tokenizer.pad_token = tokenizer.eos_token
```

2. **验证最大长度配置**：
```yaml
data:
  max_prompt_length: 512
  max_response_length: 2048
# 总长度不应超过模型的最大长度
```

### Megatron 特定问题

#### 问题：Megatron 检查点加载失败

**症状**：无法加载 Megatron 检查点

**解决方案**：

1. **启用 mbridge 转换**：
```yaml
actor_rollout_ref:
  actor:
    megatron:
      use_mbridge: true
```

2. **将 HuggingFace 转换为 Megatron 格式**：
```bash
python tools/convert_hf_to_megatron.py \
    --hf_model_path /path/to/hf/model \
    --save_path /path/to/megatron/checkpoint
```

#### 问题：AMD GPU 上的 Megatron

**当前限制**：AMD GPU 不支持 Megatron-LM 后端。请改用 FSDP 后端：

```yaml
actor_rollout_ref:
  model:
    backend: fsdp
```

### 调试技巧

#### 启用详细日志

```yaml
trainer:
  logging_level: DEBUG
```

```bash
export VERL_DEBUG=1
export RAY_DEDUP_LOGS=0
```

#### 检查 GPU 利用率

```bash
watch -n 1 nvidia-smi
```

#### 分析训练

```python
# 在训练循环中添加分析
import torch.profiler

with torch.profiler.profile(
    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
    record_shapes=True,
) as prof:
    trainer.fit()
prof.export_chrome_trace("trace.json")
```

## 资源

- GitHub Issues: https://github.com/volcengine/verl/issues
- 文档: https://verl.readthedocs.io/
- 社区 Slack: verl-project
