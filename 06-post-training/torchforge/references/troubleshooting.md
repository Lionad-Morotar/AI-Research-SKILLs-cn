# torchforge 故障排除指南

## GPU 资源问题

### 问题：GPU 不足

**症状**："Insufficient GPU resources" 错误

**解决方案**：

1. **降低服务需求**：
```yaml
services:
  generator:
    procs: 1
    with_gpus: true
  trainer:
    procs: 1
    with_gpus: true
  # 移除 ref_model 或使用 CPU
```

2. **在 CPU 上运行参考模型**：
```yaml
ref_model:
  with_gpus: false  # 在 CPU 上运行
```

3. **在服务之间共享资源**：
```yaml
services:
  generator:
    procs: 1
    num_replicas: 1
    colocate_with: trainer  # 与 trainer 共享 GPU
```

### 问题：最低 GPU 需求

**参考**：
- SFT：2+ GPU（trainer + generator）
- GRPO：3+ GPU（trainer + generator + ref_model）
- 大型模型：8+ GPU 并启用张量并行

## 内存问题

### 问题：生成过程中 OOM

**症状**：vLLM 中出现 CUDA OOM

**解决方案**：

1. **减小批次大小**：
```yaml
grpo:
  n_samples: 4  # 从 8 减小
```

2. **减小序列长度**：
```yaml
training:
  seq_len: 2048  # 从 4096 减小
```

3. **减少 vLLM 内存占用**：
```yaml
generator:
  gpu_memory_utilization: 0.7  # 从 0.9 减小
```

### 问题：训练过程中 OOM

**症状**：反向传播时出现 CUDA OOM

**解决方案**：

1. **启用梯度检查点**：
```yaml
training:
  gradient_checkpointing: true
```

2. **增加梯度累积**：
```yaml
training:
  gradient_accumulation_steps: 8  # 从 4 增加
```

3. **减小批次大小**：
```yaml
training:
  batch_size: 2  # 从 4 减小
```

## 权重同步问题

### 问题：权重同步缓慢

**症状**：训练和生成之间长时间暂停

**解决方案**：

1. **启用 RDMA**（如果可用）：
```bash
export TORCHSTORE_USE_RDMA=1
```

2. **降低同步频率**：
```yaml
training:
  sync_interval: 10  # 每 10 步同步一次
```

3. **使用共置服务**：
```yaml
services:
  generator:
    colocate_with: trainer
```

### 问题：权重同步失败

**症状**：权重传输错误、权重过期

**解决方案**：

1. **检查网络连接**：
```bash
ping other_node
```

2. **增加超时时间**：
```yaml
services:
  weight_sync_timeout: 600  # 10 分钟
```

3. **启用同步验证**：
```yaml
training:
  verify_weight_sync: true
```

## 训练稳定性问题

### 问题：策略崩溃

**症状**：熵降至零、奖励停止提升

**解决方案**：

1. **增加 KL 惩罚系数**：
```yaml
grpo:
  beta: 0.2  # 从 0.1 增加
```

2. **添加熵奖励**：
```yaml
training:
  entropy_coef: 0.01
```

3. **降低学习率**：
```yaml
training:
  learning_rate: 5e-7  # 从 1e-6 降低
```

### 问题：损失尖峰

**症状**：损失突然增加、训练不稳定

**解决方案**：

1. **启用梯度裁剪**：
```yaml
training:
  max_grad_norm: 1.0
```

2. **减小裁剪范围**：
```yaml
grpo:
  clip_low: 0.1   # 从 0.2 减小
  clip_high: 0.18 # 从 0.28 减小
```

3. **使用学习率预热**：
```yaml
training:
  warmup_steps: 100
```

### 问题：训练发散

**症状**：损失变为 NaN、模型输出乱码

**解决方案**：

1. **检查数据问题**：
```python
# 验证没有空序列
for batch in dataset:
    assert batch.input_ids.numel() > 0
```

2. **使用 BF16 代替 FP16**：
```yaml
training:
  dtype: bfloat16
```

3. **大幅降低学习率**：
```yaml
training:
  learning_rate: 1e-7
```

## 服务问题

### 问题：服务启动失败

**症状**：服务无法初始化

**解决方案**：

1. **检查资源可用性**：
```bash
nvidia-smi  # 验证 GPU 可用性
```

2. **增加启动超时时间**：
```yaml
services:
  startup_timeout: 600
```

3. **检查模型路径**：
```python
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained("model_path")  # 验证可访问
```

### 问题：生成器无响应

**症状**：生成挂起、超时

**解决方案**：

1. **检查 vLLM 状态**：
```python
# 添加健康检查
await generator.health_check.route()
```

2. **重启服务**：
```python
await generator.restart.fanout()
```

3. **减少并发请求数**：
```yaml
generator:
  max_concurrent_requests: 10
```

## Monarch 问题

### 问题：Monarch Actor 失败

**症状**：Actor 崩溃、通信错误

**解决方案**：

1. **启用容错机制**：
```yaml
monarch:
  fault_tolerance: true
  max_restarts: 3
```

2. **增加 Actor 内存**：
```yaml
services:
  actor_memory_mb: 4096
```

3. **检查 Monarch 日志**：
```bash
export MONARCH_LOG_LEVEL=DEBUG
```

### 问题：分布式通信死锁

**症状**：训练挂起、无进展

**解决方案**：

1. **检查阻塞调用**：
```python
# 正确使用 async/await
result = await service.method.route(args)  # 正确
# result = service.method.route(args).wait()  # 可能死锁
```

2. **添加超时**：
```python
result = await asyncio.wait_for(
    service.method.route(args),
    timeout=60.0
)
```

## 安装问题

### 问题：PyTorch 版本不匹配

**症状**：导入错误、CUDA 错误

**解决方案**：

1. **使用提供的安装脚本**：
```bash
./scripts/install.sh
```

2. **验证版本**：
```python
import torch
print(torch.__version__)  # 应为 2.9.0+
```

3. **清理后重新安装**：
```bash
pip uninstall torch torchvision torchaudio
./scripts/install.sh
```

### 问题：Monarch 安装失败

**症状**：无法导入 monarch

**解决方案**：

1. **从源码安装**：
```bash
git clone https://github.com/meta-pytorch/monarch
cd monarch && pip install -e .
```

2. **检查 CUDA 兼容性**：
```bash
nvcc --version  # 应与 PyTorch CUDA 匹配
```

## 调试技巧

### 启用详细日志

```bash
export FORGE_DEBUG=1
export MONARCH_LOG_LEVEL=DEBUG
```

### 分析服务性能

```python
# 添加性能分析
with torch.profiler.profile() as prof:
    result = await trainer.train_step.route(batch)
prof.export_chrome_trace("trace.json")
```

### 监控 GPU 利用率

```bash
watch -n 1 nvidia-smi
```

### 单独测试服务

```python
# 测试生成器
completions = await generator.generate.route(
    prompts=["Hello"],
    max_tokens=10,
)
print(completions[0].text)

# 测试训练器
result = await trainer.train_step.route(dummy_batch)
print(result.loss)
```

## 实验性警告

Monarch 和 torchforge 均为实验性项目。请预期：
- 版本之间 API 可能变更
- 功能可能不完整
- 边缘情况可能存在 bug

请查看 Discord 获取最新更新和解决方案。

## 资源

- GitHub Issues: https://github.com/meta-pytorch/torchforge/issues
- Discord: https://discord.gg/YsTYBh6PD9
- Monarch Issues: https://github.com/meta-pytorch/monarch/issues
