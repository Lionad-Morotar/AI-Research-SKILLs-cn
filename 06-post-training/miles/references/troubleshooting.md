# miles 故障排除指南

## FP8 训练问题

### 问题：FP8 训练崩溃

**症状**：损失爆炸、NaN 值、奖励崩溃

**解决方案**：

1. **使用块缩放**：
```bash
--fp8-recipe blockwise
export NVTE_FP8_BLOCK_SCALING_FP32_SCALES=1
```

2. **为 MoE 模型启用 R3**：
```bash
--use-r3
```

3. **降低学习率**：
```bash
--lr 5e-7  # 从 1e-6 降低
```

4. **从 BF16 预热启动**：
```bash
--warmup-steps 100
--warmup-precision bf16
```

### 问题：FP8 与 BF16 精度差距

**症状**：FP8 模型表现不如 BF16 基线

**解决方案**：

1. **对激活值使用 E4M3 格式**：
```bash
--fp8-format e4m3
```

2. **启用动态缩放**：
```bash
--fp8-dynamic-scaling
```

3. **跳过敏感层**：
```bash
--fp8-skip-layers "lm_head,embed"
```

## 训练-推理不匹配问题

### 问题：策略偏离

**症状**：模型在训练和推理之间的行为不一致

**解决方案**：

1. **启用 Rollout Routing Replay**：
```bash
--use-r3
```

2. **使用重要性采样校正**：
```bash
--use-tis --tis-threshold 0.9
```

3. **验证对数概率匹配**：
```bash
--verify-logprobs
```

### 问题：专家路由不匹配 (MoE)

**症状**：训练与推理时激活的专家不同

**解决方案**：

1. **启用 R3**：
```bash
--use-r3
--r3-buffer-size 1000
```

2. **使用确定性路由**：
```bash
--deterministic-expert-routing
```

## INT4 训练问题

### 问题：INT4 精度下降

**症状**：性能比 BF16 或 FP8 差

**解决方案**：

1. **增加组大小**：
```bash
--int4-group-size 256  # 从 128 增加
```

2. **对敏感层使用混合精度**：
```bash
--int4-skip-layers "lm_head,embed,layer_norm"
```

3. **从 BF16 热启动**：
```bash
--warmup-steps 100
--warmup-precision bf16
```

4. **增加学习率**（INT4 通常需要更高的学习率）：
```bash
--lr 2e-6  # 从 1e-6 增加
```

### 问题：INT4 预期节省但仍 OOM

**症状**：使用 INT4 仍然内存不足

**解决方案**：

1. **验证环境变量**：
```bash
export OPEN_TRAINING_INT4_FAKE_QAT_FLAG=1
```

2. **检查组大小对齐**：
```bash
# 组大小必须能整除隐藏维度
--int4-group-size 128  # 必须能整除 hidden_size
```

## 推测性 RL 问题

### 问题：低接受率

**症状**：草稿模型 token 频繁被拒绝

**解决方案**：

1. **减少前瞻步数**：
```bash
--spec-lookahead 3  # 从 5 减少
```

2. **更频繁地更新草稿模型**：
```bash
--online-sft-interval 5  # 从 10 减少
```

3. **增加草稿模型学习率**：
```bash
--draft-lr 1e-5  # 增加
```

### 问题：草稿模型漂移

**症状**：接受率随时间下降

**解决方案**：

1. **启用在线 SFT**：
```bash
--online-sft-interval 5
```

2. **使用 EMA 更新草稿模型**：
```bash
--draft-ema-decay 0.99
```

3. **定期重新初始化草稿模型**：
```bash
--reinit-draft-interval 1000
```

### 问题：推测性训练比预期慢

**症状**：未达到预期的 25%+ 加速

**解决方案**：

1. **验证草稿模型足够小**：
```bash
# 草稿模型大小应为目标的 1/4 到 1/10
```

2. **检查前瞻步数是否最优**：
```bash
--spec-lookahead 5  # 大多数模型的最佳值
```

3. **性能分析找出瓶颈**：
```bash
--profile-speculative
```

## 权重同步问题

### 问题：零拷贝同步失败

**症状**：CUDA IPC 错误、权重损坏

**解决方案**：

1. **验证 CUDA IPC 支持**：
```bash
nvidia-smi topo -m  # 检查 GPU 拓扑
```

2. **回退到标准同步**：
```bash
# 移除 --use-zero-copy-sync
```

3. **增加桶大小**：
```bash
--sync-bucket-size 2147483648  # 2GB
```

### 问题：零拷贝但权重同步仍然慢

**症状**：权重同步仍然缓慢

**解决方案**：

1. **使用同置模式**：
```bash
--colocate
```

2. **启用异步权重传输**：
```bash
--async-weight-sync
```

## MoE 特定问题

### 问题：专家负载不均衡

**症状**：某些专家负载过重，其他未被使用

**解决方案**：

1. **启用负载均衡损失**：
```bash
--aux-loss-coef 0.01
```

2. **使用容量因子**：
```bash
--moe-capacity-factor 1.25
```

### 问题：专家并行 OOM

**症状**：大型 MoE 模型 OOM

**解决方案**：

1. **增加专家并行度**：
```bash
--expert-model-parallel-size 8  # 从 4 增加
```

2. **减少每 GPU 批次大小**：
```bash
--micro-batch-size 1
```

3. **启用专家卸载**：
```bash
--offload-experts
```

## 多智能体问题

### 问题：协同进化不稳定

**症状**：智能体震荡或一个智能体占主导

**解决方案**：

1. **使用交替更新**：
```yaml
co_evolution:
  strategy: alternating
```

2. **降低协同进化频率**：
```bash
--co-evolution-interval 20  # 从 10 增加
```

3. **增加种群多样性**：
```yaml
co_evolution:
  population_size: 4
```

## 调试技巧

### 启用详细日志

```bash
--log-level DEBUG
export MILES_DEBUG=1
```

### 检查 FP8 张量

```python
# 验证 FP8 是否激活
for name, param in model.named_parameters():
    print(f"{name}: {param.dtype}")
```

### 性能分析训练

```bash
--profile
--profile-dir /path/to/profile
```

### 验证 R3 是否工作

```python
# 检查路由是否被记录
sample = samples[0]
assert sample.rollout_routed_experts is not None
assert len(sample.rollout_routed_experts) > 0
```

### 监控 GPU 内存

```bash
watch -n 1 nvidia-smi
```

## 资源

- GitHub Issues: https://github.com/radixark/miles/issues
- Unified FP8 Blog: https://lmsys.org/blog/2025-11-25-fp8-rl/
- Train-Inference Mismatch Tutorial: https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/blob/main/rlhf/slime/mismatch/blog-en.md
- SGLang Discord: 社区支持
