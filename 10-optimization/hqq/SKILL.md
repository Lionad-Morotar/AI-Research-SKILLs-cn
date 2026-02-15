---
name: hqq-quantization
description: 大语言模型的半二次量化,无需校准数据。当需要将模型量化为 4/3/2-bit 精度而无需校准数据集、需要快速量化工作流,或使用 vLLM 或 HuggingFace Transformers 部署时使用。
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [Quantization, HQQ, Optimization, Memory Efficiency, Inference, Model Compression]
dependencies: [hqq>=0.2.0, torch>=2.0.0]
---

# HQQ - 半二次量化

快速、无校准的权重量化,支持 8/4/3/2/1-bit 精度以及多种优化后端。

## 何时使用 HQQ

**使用 HQQ 的场景:**
- 无校准数据量化模型(无需数据集)
- 需要快速量化(相比 GPTQ/AWQ 的数小时,只需数分钟)
- 使用 vLLM 或 HuggingFace Transformers 部署
- 使用 LoRA/PEFT 微调量化模型
- 尝试极限量化(2-bit, 1-bit)

**主要优势:**
- **无需校准**: 无需样本数据即可即时量化任何模型
- **多种后端**: PyTorch、ATEN、TorchAO、Marlin、BitBlas 优化推理
- **灵活精度**: 8/4/3/2/1-bit,可配置分组大小
- **框架集成**: 原生支持 HuggingFace 和 vLLM
- **兼容 PEFT**: 使用 LoRA 微调量化模型

**替代方案:**
- **AWQ**: 需要基于校准的精度,生产环境服务
- **GPTQ**: 有校准数据时追求最大精度
- **bitsandbytes**: 简单的 8-bit/4-bit,无需自定义后端
- **llama.cpp/GGUF**: CPU 推理,Apple Silicon 部署

## 快速开始

### 安装

```bash
pip install hqq

# 特定后端
pip install hqq[torch]      # PyTorch 后端
pip install hqq[torchao]    # TorchAO int4 后端
pip install hqq[bitblas]    # BitBlas 后端
pip install hqq[marlin]     # Marlin 后端
```

### 基础量化

```python
from hqq.core.quantize import BaseQuantizeConfig, HQQLinear
import torch.nn as nn

# 配置量化
config = BaseQuantizeConfig(
    nbits=4,           # 4-bit 量化
    group_size=64,     # 量化分组大小
    axis=1             # 沿输出维度量化
)

# 量化线性层
linear = nn.Linear(4096, 4096)
hqq_linear = HQQLinear(linear, config)

# 正常使用
output = hqq_linear(input_tensor)
```

### 使用 HuggingFace 量化完整模型

```python
from transformers import AutoModelForCausalLM, HqqConfig

# 配置 HQQ
quantization_config = HqqConfig(
    nbits=4,
    group_size=64,
    axis=1
)

# 加载并量化
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.1-8B",
    quantization_config=quantization_config,
    device_map="auto"
)

# 模型已量化,可直接使用
```

## 核心概念

### 量化配置

HQQ 使用 `BaseQuantizeConfig` 定义量化参数:

```python
from hqq.core.quantize import BaseQuantizeConfig

# 标准 4-bit 配置
config_4bit = BaseQuantizeConfig(
    nbits=4,           # 每权重位数 (1-8)
    group_size=64,     # 每个量化分组的权重数
    axis=1             # 0=输入维度, 1=输出维度
)

# 激进的 2-bit 配置
config_2bit = BaseQuantizeConfig(
    nbits=2,
    group_size=16,     # 低位宽使用更小的分组
    axis=1
)

# 按层类型混合精度
layer_configs = {
    "self_attn.q_proj": BaseQuantizeConfig(nbits=4, group_size=64),
    "self_attn.k_proj": BaseQuantizeConfig(nbits=4, group_size=64),
    "self_attn.v_proj": BaseQuantizeConfig(nbits=4, group_size=64),
    "mlp.gate_proj": BaseQuantizeConfig(nbits=2, group_size=32),
    "mlp.up_proj": BaseQuantizeConfig(nbits=2, group_size=32),
    "mlp.down_proj": BaseQuantizeConfig(nbits=4, group_size=64),
}
```

### HQQLinear 层

替换 `nn.Linear` 的核心量化层:

```python
from hqq.core.quantize import HQQLinear
import torch

# 创建量化层
linear = torch.nn.Linear(4096, 4096)
hqq_layer = HQQLinear(linear, config)

# 访问量化权重
W_q = hqq_layer.W_q           # 量化后的权重
scale = hqq_layer.scale       # 缩放因子
zero = hqq_layer.zero         # 零点

# 反量化以供检查
W_dequant = hqq_layer.dequantize()
```

### 后端

HQQ 支持多种推理后端以适应不同硬件:

```python
from hqq.core.quantize import HQQLinear

# 可用后端
backends = [
    "pytorch",          # 纯 PyTorch (默认)
    "pytorch_compile",  # torch.compile 优化
    "aten",            # 自定义 CUDA 内核
    "torchao_int4",    # TorchAO int4 矩阵乘法
    "gemlite",         # GemLite CUDA 内核
    "bitblas",         # BitBlas 优化
    "marlin",          # Marlin 4-bit 内核
]

# 全局设置后端
HQQLinear.set_backend("torchao_int4")

# 或按层设置
hqq_layer.set_backend("marlin")
```

**后端选择指南:**
| Backend | 最适合场景 | 要求 |
|---------|-----------|------|
| pytorch | 兼容性 | 任意 GPU |
| pytorch_compile | 中等加速 | torch>=2.0 |
| aten | 良好平衡 | CUDA GPU |
| torchao_int4 | 4-bit 推理 | 已安装 torchao |
| marlin | 最大 4-bit 速度 | Ampere+ GPU |
| bitblas | 灵活位宽 | 已安装 bitblas |

## HuggingFace 集成

### 加载预量化模型

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

# 从 Hub 加载 HQQ 量化模型
model = AutoModelForCausalLM.from_pretrained(
    "mobiuslabsgmbh/Llama-3.1-8B-HQQ-4bit",
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B")

# 正常使用
inputs = tokenizer("Hello, world!", return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=50)
```

### 量化并保存

```python
from transformers import AutoModelForCausalLM, HqqConfig

# 量化
config = HqqConfig(nbits=4, group_size=64)
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.1-8B",
    quantization_config=config,
    device_map="auto"
)

# 保存量化模型
model.save_pretrained("./llama-8b-hqq-4bit")

# 推送到 Hub
model.push_to_hub("my-org/Llama-3.1-8B-HQQ-4bit")
```

### 混合精度量化

```python
from transformers import AutoModelForCausalLM, HqqConfig

# 按层类型设置不同精度
config = HqqConfig(
    nbits=4,
    group_size=64,
    # 注意力层: 更高精度
    # MLP 层: 更低精度以节省内存
    dynamic_config={
        "attn": {"nbits": 4, "group_size": 64},
        "mlp": {"nbits": 2, "group_size": 32}
    }
)
```

## vLLM 集成

### 使用 vLLM 服务 HQQ 模型

```python
from vllm import LLM, SamplingParams

# 加载 HQQ 量化模型
llm = LLM(
    model="mobiuslabsgmbh/Llama-3.1-8B-HQQ-4bit",
    quantization="hqq",
    dtype="float16"
)

# 生成
sampling_params = SamplingParams(temperature=0.7, max_tokens=100)
outputs = llm.generate(["What is machine learning?"], sampling_params)
```

### 使用自定义 HQQ 配置的 vLLM

```python
from vllm import LLM

llm = LLM(
    model="meta-llama/Llama-3.1-8B",
    quantization="hqq",
    quantization_config={
        "nbits": 4,
        "group_size": 64
    }
)
```

## PEFT/LoRA 微调

### 微调量化模型

```python
from transformers import AutoModelForCausalLM, HqqConfig
from peft import LoraConfig, get_peft_model

# 加载量化模型
quant_config = HqqConfig(nbits=4, group_size=64)
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.1-8B",
    quantization_config=quant_config,
    device_map="auto"
)

# 应用 LoRA
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)

# 使用 Trainer 或自定义循环正常训练
```

### QLoRA 风格训练

```python
from transformers import TrainingArguments, Trainer

training_args = TrainingArguments(
    output_dir="./hqq-lora-output",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    num_train_epochs=3,
    fp16=True,
    logging_steps=10,
    save_strategy="epoch"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    data_collator=data_collator
)

trainer.train()
```

## 量化工作流

### 工作流 1: 快速模型压缩

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, HqqConfig

# 1. 配置量化
config = HqqConfig(nbits=4, group_size=64)

# 2. 加载并量化(无需校准!)
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.1-8B",
    quantization_config=config,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B")

# 3. 验证质量
prompt = "The capital of France is"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=20)
print(tokenizer.decode(outputs[0]))

# 4. 保存
model.save_pretrained("./llama-8b-hqq")
tokenizer.save_pretrained("./llama-8b-hqq")
```

### 工作流 2: 优化推理速度

```python
from hqq.core.quantize import HQQLinear
from transformers import AutoModelForCausalLM, HqqConfig

# 1. 使用最优后端量化
config = HqqConfig(nbits=4, group_size=64)
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.1-8B",
    quantization_config=config,
    device_map="auto"
)

# 2. 设置快速后端
HQQLinear.set_backend("marlin")  # 或 "torchao_int4"

# 3. 编译以获得额外加速
import torch
model = torch.compile(model)

# 4. 基准测试
import time
inputs = tokenizer("Hello", return_tensors="pt").to(model.device)
start = time.time()
for _ in range(10):
    model.generate(**inputs, max_new_tokens=100)
print(f"平均时间: {(time.time() - start) / 10:.2f}s")
```

## 最佳实践

1. **从 4-bit 开始**: 大多数模型的质量/大小最佳平衡
2. **使用 group_size=64**: 良好平衡;极限量化时使用更小值
3. **明智选择后端**: Ampere+ 用 Marlin 做 4-bit,灵活场景用 TorchAO
4. **验证质量**: 量化后始终测试生成质量
5. **混合精度**: 保持注意力层较高精度,更多压缩 MLP
6. **PEFT 训练**: 使用 LoRA r=16-32 获得良好微调效果

## 常见问题

**量化时内存不足:**
```python
# 逐层量化
from hqq.models.hf.base import AutoHQQHFModel

model = AutoHQQHFModel.from_pretrained(
    "meta-llama/Llama-3.1-8B",
    quantization_config=config,
    device_map="sequential"  # 顺序加载层
)
```

**推理速度慢:**
```python
# 切换到优化后端
from hqq.core.quantize import HQQLinear
HQQLinear.set_backend("marlin")  # 需要 Ampere+ GPU

# 或编译
model = torch.compile(model, mode="reduce-overhead")
```

**2-bit 质量差:**
```python
# 使用更小的分组大小
config = BaseQuantizeConfig(
    nbits=2,
    group_size=16,  # 低位宽时更小的分组有帮助
    axis=1
)
```

## 参考资料

- **[高级用法](references/advanced-usage.md)** - 自定义后端、混合精度、优化
- **[故障排除](references/troubleshooting.md)** - 常见问题、调试、基准测试

## 资源

- **仓库**: https://github.com/mobiusml/hqq
- **论文**: Half-Quadratic Quantization
- **HuggingFace 模型**: https://huggingface.co/mobiuslabsgmbh
- **版本**: 0.2.0+
- **许可证**: Apache 2.0
