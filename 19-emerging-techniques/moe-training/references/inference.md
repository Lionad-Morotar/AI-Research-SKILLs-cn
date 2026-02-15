# MoE 推理优化

基于 MoE-Inference-Bench 研究（arXiv 2508.17467, 2024）的 MoE 推理优化完整指南。

## 目录
- 性能指标
- vLLM 优化
- 量化
- 专家并行
- 优化技术
- 生产部署

## 性能指标

**来源**：MoE-Inference-Bench（arXiv 2508.17467）

### 关键指标

1. **首 token 时间（TTFT）**
   - 生成首 token 前的延迟
   - 对用户体验至关重要

2. **token 间延迟（ITL）**
   - 连续 token 之间的时间
   - 影响流式体验

3. **吞吐量**
   - 公式：`(批次大小 × (输入 + 输出 token 数)) / 总延迟`
   - 越高越好

### 基准结果（H100 GPU）

**大语言模型性能**：
- **OLMoE-1B-7B**：最高吞吐量
- **Mixtral-8x7B**：最高准确率，较低吞吐量
- **Qwen3-30B**：高准确率，中等吞吐量

**视觉语言模型性能**：
- **DeepSeek-VL2-Tiny**：最快，最低准确率
- **DeepSeek-VL2**：最高准确率，最低吞吐量

## vLLM 优化

**来源**：MoE-Inference-Bench 2024、vLLM 文档

### 专家并行

将专家分布到多个 GPU 以并行执行。

```python
from vllm import LLM, SamplingParams

# 启用专家并行
llm = LLM(
    model="mistralai/Mixtral-8x7B-v0.1",
    tensor_parallel_size=2,      # 张量并行
    enable_expert_parallel=True,  # 专家并行
    gpu_memory_utilization=0.9
)

# 生成
outputs = llm.generate(
    prompts=["What is mixture of experts?"],
    sampling_params=SamplingParams(temperature=0.7, max_tokens=256)
)
```

### 并行策略

**来自 MoE-Inference-Bench**：

| 策略 | 吞吐量增益 | 最适合 |
|------|-----------|--------|
| **张量并行** | 高 | 大模型、多 GPU |
| **专家并行** | 中 | MoE 特定、多专家 |
| **流水线并行** | 低 | 非常大的模型 |

**建议**：张量并行对 MoE 模型最有效

### 融合 MoE 内核

**性能增益**：12-18% 吞吐量提升

```python
# vLLM 在可用时自动使用融合内核
llm = LLM(
    model="mistralai/Mixtral-8x7B-v0.1",
    use_v2_block_manager=True  # 启用融合 MoE 内核
)
```

**作用**：
- 减少内核启动开销
- 将多个操作合并为单个内核
- 更好的 GPU 利用率

## 量化

**来源**：MoE-Inference-Bench 量化分析

### FP8 量化

**性能**：比 FP16 提高 20-30% 吞吐量

```python
from vllm import LLM

# FP8 量化
llm = LLM(
    model="mistralai/Mixtral-8x7B-v0.1",
    quantization="fp8"  # FP8 量化
)
```

**权衡**：
- 吞吐量：+20-30%
- 内存：-40-50%
- 准确率：最小退化（<1%）

### INT8 量化

```python
# INT8 仅权重量化
llm = LLM(
    model="mistralai/Mixtral-8x7B-v0.1",
    quantization="awq"  # 或 "gptq"
)
```

**性能**：
- 吞吐量：+15-20%
- 内存：-50-60%
- 质量：轻微退化（1-2%）

## 专家配置

**来源**：MoE-Inference-Bench 超参数分析

### 激活专家

**关键发现**：单专家激活 → 50-80% 更高吞吐量

```python
# Top-1 路由（最佳吞吐量）
# Mixtral 默认是 top-2，但 top-1 可在推理时强制执行

# 模型架构决定这一点
# 运行时无法更改，但影响部署规划
```

**性能 vs 专家**：
- 1 个专家/token：比 top-2 高 50-80% 吞吐量
- 2 个专家/token：平衡（Mixtral 默认）
- 3+ 个专家/token：较低吞吐量，较高质量

### 专家总数

**扩展**：非线性，高数量时收益递减

| 专家总数 | 吞吐量 | 内存 |
|---------|--------|------|
| 8 | 基线 | 基线 |
| 16 | +15% | +20% |
| 32 | +25% | +45% |
| 64 | +30% | +90% |
| 128 | +32% | +180% |

**建议**：8-32 个专家实现最佳吞吐量/内存

### FFN 维度

**关键发现**：性能随 FFN 大小增加而下降

```python
# 更小的 FFN = 更好的吞吐量
# 权衡：模型容量 vs 推理速度
```

| FFN 维度 | 吞吐量 | 质量 |
|---------|--------|------|
| 2048 | 高 | 中等 |
| 4096 | 中等 | 高 |
| 8192 | 低 | 非常高 |

## 优化技术

**来源**：MoE-Inference-Bench 优化实验

### 1. 推测解码

**性能**：1.5-2.5 倍加速

```python
from vllm import LLM, SamplingParams

# 主模型（大 MoE）
main_model = LLM(model="mistralai/Mixtral-8x7B-v0.1")

# 草稿模型（小、快）
draft_model = LLM(model="Qwen/Qwen3-1.7B")

# 使用草稿模型的推测解码
# 如果指定了草稿模型，vLLM 会自动处理
```

**最佳草稿模型**（来自研究）：
- 中等规模（1.7B-3B 参数）
- Qwen3-1.7B 最有效
- 太小（<1B）：接受率低
- 太大（>7B）：开销占主导

### 2. 专家剪枝

**性能**：50% 剪枝 → 显著吞吐量提升

```python
# 离线剪枝最少使用的专家
# 示例：按使用量保留前 50% 专家

# 需要在代表性数据上分析：
# 1. 跟踪专家利用率
# 2. 剪枝未使用/很少使用的专家
# 3. 微调剪枝后的模型（可选）
```

**权衡**：
- 50% 剪枝：+40-60% 吞吐量，-2-5% 准确率
- 75% 剪枝：+80-120% 吞吐量，-5-15% 准确率

### 3. 批次大小调优

```python
# 更大批次 = 更好吞吐量（直到 OOM）
llm = LLM(
    model="mistralai/Mixtral-8x7B-v0.1",
    max_num_seqs=256,        # 最大批次大小
    max_num_batched_tokens=8192  # 批次中总 token 数
)
```

**最佳批次大小**（H100）：
- Mixtral-8x7B：64-128
- 更小的 MoE（8 个专家）：128-256
- 更大的 MoE（>16 个专家）：32-64

## 生产部署

### 单 GPU（消费级硬件）

```python
from vllm import LLM

# 单 GPU 优化
llm = LLM(
    model="mistralai/Mixtral-8x7B-v0.1",
    gpu_memory_utilization=0.95,  # 使用 95% 显存
    max_num_seqs=32,              # 较小批次
    quantization="awq"            # 量化以适应
)
```

**最低要求**：
- Mixtral-8x7B：48GB 显存（FP16）或 24GB（INT8）
- 不需要专家并行

### 多 GPU（数据中心）

```python
# 张量并行 + 专家并行
llm = LLM(
    model="mistralai/Mixtral-8x7B-v0.1",
    tensor_parallel_size=2,       # 拆分到 2 个 GPU
    enable_expert_parallel=True,  # 分布专家
    gpu_memory_utilization=0.9
)
```

**扩展策略**：
- 2 个 GPU：张量并行
- 4+ 个 GPU：张量 + 专家并行
- 8+ 个 GPU：考虑流水线并行

### 生产配置

```python
# 生产优化
llm = LLM(
    model="mistralai/Mixtral-8x7B-v0.1",

    # 并行
    tensor_parallel_size=2,
    enable_expert_parallel=True,

    # 内存
    gpu_memory_utilization=0.9,
    swap_space=4,  # 4GB CPU 交换

    # 性能
    use_v2_block_manager=True,  # 融合内核
    max_num_seqs=64,
    max_num_batched_tokens=4096,

    # 可选：量化
    quantization="fp8"
)
```

### 监控

```python
import time

# 跟踪指标
def monitor_inference(llm, prompts):
    start = time.time()
    outputs = llm.generate(prompts)
    end = time.time()

    total_time = end - start
    total_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)

    print(f"吞吐量：{total_tokens / total_time:.2f} tokens/秒")
    print(f"延迟：{total_time / len(prompts):.2f} 秒/请求")

    return outputs

# 使用
outputs = monitor_inference(llm, ["提示词 1", "提示词 2"])
```

## 优化检查清单

**来自 MoE-Inference-Bench 最佳实践：**

- [ ] 使用 FP8 量化（20-30% 加速）
- [ ] 启用融合 MoE 内核（12-18% 加速）
- [ ] 为硬件调优批次大小
- [ ] 多 GPU 使用张量并行
- [ ] 考虑推测解码（1.5-2.5 倍加速）
- [ ] 分析专家利用率，必要时剪枝
- [ ] 优化激活专家数（top-1 vs top-2）
- [ ] 监控并调优 GPU 内存利用率

## 资源

- **MoE-Inference-Bench**：https://arxiv.org/abs/2508.17467
- **vLLM 文档**：https://docs.vllm.ai
- **PyTorch MoE 优化**：https://pytorch.org/blog/accelerating-moe-model/
