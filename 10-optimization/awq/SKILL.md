---
name: awq-quantization
description: 激活感知权重量化，用于4位大语言模型压缩，可实现3倍加速且精度损失极小。适用于在有限GPU内存上部署大模型（7B-70B），需要比GPTQ更快的推理速度且更好地保持精度，或用于指令微调和多模态模型。MLSys 2024最佳论文奖得主。
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [Optimization, AWQ, Quantization, 4-Bit, Activation-Aware, Memory Optimization, Fast Inference, vLLM Integration, Marlin Kernels]
dependencies: [autoawq, transformers>=4.45.0, torch>=2.0.0]
---

# AWQ（激活感知权重量化）

4位量化技术，基于激活模式保留显著权重，实现3倍加速且精度损失极小。

## 何时使用AWQ

**使用AWQ的场景：**
- 需要4位量化且精度损失<5%
- 部署指令微调或聊天模型（AWQ泛化能力更好）
- 希望相比FP16获得约2.5-3倍推理加速
- 使用vLLM进行生产环境服务
- 拥有Ampere+ GPU（A100、H100、RTX 40xx）以支持Marlin内核

**改用GPTQ的场景：**
- 需要最大的生态系统兼容性（更多工具支持GPTQ）
- 专门使用ExLlamaV2后端
- 拥有不支持Marlin的旧款GPU

**改用bitsandbytes的场景：**
- 需要零校准开销（即时量化）
- 希望使用QLoRA进行微调
- 偏好更简单的集成方式

## 快速开始

### 安装

```bash
# 默认（Triton内核）
pip install autoawq

# 带优化CUDA内核 + Flash Attention
pip install autoawq[kernels]

# Intel CPU/XPU优化
pip install autoawq[cpu]
```

**系统要求**：Python 3.8+、CUDA 11.8+、计算能力7.5+

### 加载预量化模型

```python
from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer

model_name = "TheBloke/Mistral-7B-Instruct-v0.2-AWQ"

model = AutoAWQForCausalLM.from_quantized(
    model_name,
    fuse_layers=True  # Enable fused attention for speed
)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Generate
inputs = tokenizer("Explain quantum computing", return_tensors="pt").to("cuda")
outputs = model.generate(**inputs, max_new_tokens=200)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

### 量化自己的模型

```python
from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer

model_path = "mistralai/Mistral-7B-Instruct-v0.2"

# Load model and tokenizer
model = AutoAWQForCausalLM.from_pretrained(model_path)
tokenizer = AutoTokenizer.from_pretrained(model_path)

# Quantization config
quant_config = {
    "zero_point": True,      # Use zero-point quantization
    "q_group_size": 128,     # Group size (128 recommended)
    "w_bit": 4,              # 4-bit weights
    "version": "GEMM"        # GEMM for batch, GEMV for single-token
}

# Quantize (uses pileval dataset by default)
model.quantize(tokenizer, quant_config=quant_config)

# Save
model.save_quantized("mistral-7b-awq")
tokenizer.save_pretrained("mistral-7b-awq")
```

**耗时**：7B模型约10-15分钟，70B模型约1小时。

## AWQ vs GPTQ vs bitsandbytes

| 特性 | AWQ | GPTQ | bitsandbytes |
|---------|-----|------|--------------|
| **加速比（4位）** | ~2.5-3倍 | ~2倍 | ~1.5倍 |
| **精度损失** | <5% | ~5-10% | ~5-15% |
| **校准** | 最小（128-1K tokens） | 更大量 | 无 |
| **过拟合风险** | 低 | 较高 | 不适用 |
| **最适用于** | 生产推理 | GPU推理 | 简单集成 |
| **vLLM支持** | 原生 | 是 | 有限 |

**核心洞察**：AWQ假设并非所有权重同等重要。它保护由激活模式识别出的约1%的显著权重，在不增加混合精度开销的情况下降低量化误差。

## 内核后端

### GEMM（默认，批量推理）

```python
quant_config = {
    "zero_point": True,
    "q_group_size": 128,
    "w_bit": 4,
    "version": "GEMM"  # Best for batch sizes > 1
}
```

### GEMV（单token生成）

```python
quant_config = {
    "version": "GEMV"  # 20% faster for batch_size=1
}
```

**限制**：仅支持批次大小为1，不适合大上下文。

### Marlin（Ampere+ GPU）

```python
from transformers import AwqConfig, AutoModelForCausalLM

config = AwqConfig(
    bits=4,
    version="marlin"  # 2x faster on A100/H100
)

model = AutoModelForCausalLM.from_pretrained(
    "TheBloke/Mistral-7B-AWQ",
    quantization_config=config
)
```

**系统要求**：计算能力8.0+（A100、H100、RTX 40xx）

### ExLlamaV2（AMD兼容）

```python
config = AwqConfig(
    bits=4,
    version="exllama"  # Faster prefill, AMD GPU support
)
```

## HuggingFace Transformers集成

### 直接加载

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained(
    "TheBloke/zephyr-7B-alpha-AWQ",
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained("TheBloke/zephyr-7B-alpha-AWQ")
```

### 融合模块（推荐）

```python
from transformers import AwqConfig, AutoModelForCausalLM

config = AwqConfig(
    bits=4,
    fuse_max_seq_len=512,  # Max sequence length for fusing
    do_fuse=True           # Enable fused attention/MLP
)

model = AutoModelForCausalLM.from_pretrained(
    "TheBloke/Mistral-7B-OpenOrca-AWQ",
    quantization_config=config
)
```

**注意**：融合模块无法与FlashAttention2结合使用。

## vLLM集成

```python
from vllm import LLM, SamplingParams

# vLLM auto-detects AWQ models
llm = LLM(
    model="TheBloke/Llama-2-7B-AWQ",
    quantization="awq",
    dtype="half"
)

sampling = SamplingParams(temperature=0.7, max_tokens=200)
outputs = llm.generate(["Explain AI"], sampling)
```

## 性能基准测试

### 内存缩减

| 模型 | FP16 | AWQ 4位 | 缩减比 |
|-------|------|-----------|-----------|
| Mistral 7B | 14 GB | 5.5 GB | 2.5倍 |
| Llama 2-13B | 26 GB | 10 GB | 2.6倍 |
| Llama 2-70B | 140 GB | 35 GB | 4倍 |

### 推理速度（RTX 4090）

| 模型 | 预填充（tok/s） | 解码（tok/s） | 内存 |
|-------|-----------------|----------------|--------|
| Mistral 7B GEMM | 3,897 | 114 | 5.55 GB |
| TinyLlama 1B GEMV | 5,179 | 431 | 2.10 GB |
| Llama 2-13B GEMM | 2,279 | 74 | 10.28 GB |

### 精度（困惑度）

| 模型 | FP16 | AWQ 4位 | 退化 |
|-------|------|-----------|-------------|
| Llama 3 8B | 8.20 | 8.48 | +3.4% |
| Mistral 7B | 5.25 | 5.42 | +3.2% |
| Qwen2 72B | 4.85 | 4.95 | +2.1% |

## 自定义校准数据

```python
# Use custom dataset for domain-specific models
model.quantize(
    tokenizer,
    quant_config=quant_config,
    calib_data="wikitext",       # Or custom list of strings
    max_calib_samples=256,       # More samples = better accuracy
    max_calib_seq_len=512        # Sequence length
)

# Or provide your own samples
calib_samples = [
    "Your domain-specific text here...",
    "More examples from your use case...",
]
model.quantize(tokenizer, quant_config=quant_config, calib_data=calib_samples)
```

## 多GPU部署

```python
model = AutoAWQForCausalLM.from_quantized(
    "TheBloke/Llama-2-70B-AWQ",
    device_map="auto",  # Auto-split across GPUs
    max_memory={0: "40GB", 1: "40GB"}
)
```

## 支持的模型

35+种架构，包括：
- **Llama系列**：Llama 2/3、Code Llama、Mistral、Mixtral
- **Qwen**：Qwen、Qwen2、Qwen2.5-VL
- **其他**：Falcon、MPT、Phi、Yi、DeepSeek、Gemma
- **多模态**：LLaVA、LLaVA-Next、Qwen2-VL

## 常见问题

**量化时CUDA内存溢出**：
```python
# Reduce batch size
model.quantize(tokenizer, quant_config=quant_config, max_calib_samples=64)
```

**推理速度慢**：
```python
# Enable fused layers
model = AutoAWQForCausalLM.from_quantized(model_name, fuse_layers=True)
```

**AMD GPU支持**：
```python
# Use ExLlama backend
config = AwqConfig(bits=4, version="exllama")
```

## 弃用通知

AutoAWQ已正式弃用。对于新项目，建议考虑：
- **vLLM llm-compressor**：https://github.com/vllm-project/llm-compressor
- **MLX-LM**：适用于搭载Apple Silicon的Mac设备

现有量化模型仍可继续使用。

## 参考资料

- **论文**：AWQ: Activation-aware Weight Quantization (arXiv:2306.00978) - MLSys 2024最佳论文
- **GitHub**：https://github.com/casper-hansen/AutoAWQ
- **MIT Han Lab**：https://github.com/mit-han-lab/llm-awq
- **模型**：https://huggingface.co/models?library=awq
