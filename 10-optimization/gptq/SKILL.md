---
name: gptq
description: 针对大语言模型的后训练 4 位量化技术，精度损失极小。用于在消费级 GPU 上部署大型模型（70B、405B），需要 4 倍内存压缩且困惑度下降 <2%，或需要比 FP16 更快的推理速度（3-4 倍加速）。与 transformers 和 PEFT 集成，支持 QLoRA 微调。
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [Optimization, GPTQ, Quantization, 4-Bit, Post-Training, Memory Optimization, Consumer GPUs, Fast Inference, QLoRA, Group-Wise Quantization]
dependencies: [auto-gptq, transformers, optimum, peft]
---

# GPTQ（生成式预训练变换器量化）

一种后训练量化方法，使用分组量化将大语言模型压缩至 4 位，精度损失极小。

## 何时使用 GPTQ

**在以下情况使用 GPTQ：**
- 需要在有限的 GPU 内存上运行大型模型（70B+）
- 需要 4 倍内存压缩，精度损失 <2%
- 在消费级 GPU 上部署（RTX 4090、3090）
- 需要更快的推理速度（比 FP16 快 3-4 倍）

**在以下情况改用 AWQ：**
- 需要稍好的精度（损失 <1%）
- 拥有较新的 GPU（Ampere、Ada 架构）
- 需要 Marlin 内核支持（在某些 GPU 上快 2 倍）

**在以下情况改用 bitsandbytes：**
- 需要与 transformers 简单集成
- 需要 8 位量化（压缩较少，质量更好）
- 不需要预量化的模型文件

## 快速入门

### 安装

```bash
# 安装 AutoGPTQ
pip install auto-gptq

# 使用 Triton（仅限 Linux，更快）
pip install auto-gptq[triton]

# 使用 CUDA 扩展（更快）
pip install auto-gptq --no-build-isolation

# 完整安装
pip install auto-gptq transformers accelerate
```

### 加载预量化模型

```python
from transformers import AutoTokenizer
from auto_gptq import AutoGPTQForCausalLM

# 从 HuggingFace 加载量化模型
model_name = "TheBloke/Llama-2-7B-Chat-GPTQ"

model = AutoGPTQForCausalLM.from_quantized(
    model_name,
    device="cuda:0",
    use_triton=False  # Linux 上设为 True 以加速
)

tokenizer = AutoTokenizer.from_pretrained(model_name)

# 生成
prompt = "Explain quantum computing"
inputs = tokenizer(prompt, return_tensors="pt").to("cuda:0")
outputs = model.generate(**inputs, max_new_tokens=200)
print(tokenizer.decode(outputs[0]))
```

### 量化自己的模型

```python
from transformers import AutoTokenizer
from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig
from datasets import load_dataset

# 加载模型
model_name = "meta-llama/Llama-2-7b-chat-hf"
tokenizer = AutoTokenizer.from_pretrained(model_name)

# 量化配置
quantize_config = BaseQuantizeConfig(
    bits=4,              # 4 位量化
    group_size=128,      # 分组大小（推荐：128）
    desc_act=False,      # 激活顺序（CUDA 内核设为 False）
    damp_percent=0.01    # 阻尼因子
)

# 加载模型以进行量化
model = AutoGPTQForCausalLM.from_pretrained(
    model_name,
    quantize_config=quantize_config
)

# 准备校准数据
dataset = load_dataset("c4", split="train", streaming=True)
calibration_data = [
    tokenizer(example["text"])["input_ids"][:512]
    for example in dataset.take(128)
]

# 量化
model.quantize(calibration_data)

# 保存量化模型
model.save_quantized("llama-2-7b-gptq")
tokenizer.save_pretrained("llama-2-7b-gptq")

# 推送到 HuggingFace
model.push_to_hub("username/llama-2-7b-gptq")
```

## 分组量化

**GPTQ 工作原理**：
1. **分组权重**：将每个权重矩阵分成若干组（通常为 128 个元素）
2. **逐组量化**：每组有自己的缩放比例/零点
3. **最小化误差**：使用 Hessian 信息最小化量化误差
4. **结果**：4 位权重，精度接近 FP16

**分组大小权衡**：

| 分组大小 | 模型大小 | 精度 | 速度 | 推荐场景 |
|------------|------------|----------|-------|----------------|
| -1（按列） | 最小 | 最佳 | 最慢 | 仅限研究 |
| 32 | 较小 | 较好 | 较慢 | 需要高精度 |
| **128** | 中等 | 良好 | **快** | **推荐默认值** |
| 256 | 较大 | 较低 | 更快 | 速度优先 |
| 1024 | 最大 | 最低 | 最快 | 不推荐 |

**示例**：
```
权重矩阵: [1024, 4096] = 4.2M 个元素

分组大小 = 128:
- 分组数: 4.2M / 128 = 32,768 组
- 每组: 独立的 4 位缩放比例 + 零点
- 结果: 更好的粒度 → 更好的精度
```

## 量化配置

### 标准 4 位（推荐）

```python
from auto_gptq import BaseQuantizeConfig

config = BaseQuantizeConfig(
    bits=4,              # 4 位量化
    group_size=128,      # 标准分组大小
    desc_act=False,      # 更快的 CUDA 内核
    damp_percent=0.01    # 阻尼因子
)
```

**性能**：
- 内存：减少 4 倍（70B 模型：140GB → 35GB）
- 精度：困惑度增加约 1.5%
- 速度：比 FP16 快 3-4 倍

### 高精度（3 位配合更大分组）

```python
config = BaseQuantizeConfig(
    bits=3,              # 3 位（更多压缩）
    group_size=128,      # 保持标准分组大小
    desc_act=True,       # 更好的精度（较慢）
    damp_percent=0.01
)
```

**权衡**：
- 内存：减少 5 倍
- 精度：困惑度增加约 3%
- 速度：快 5 倍（但精度较低）

### 最高精度（4 位配合小分组）

```python
config = BaseQuantizeConfig(
    bits=4,
    group_size=32,       # 更小的分组（更好的精度）
    desc_act=True,       # 激活重排序
    damp_percent=0.005   # 更低的阻尼
)
```

**权衡**：
- 内存：减少 3.5 倍（稍大）
- 精度：困惑度增加约 0.8%（最佳）
- 速度：快 2-3 倍（内核开销）

## 内核后端

### ExLlamaV2（默认，最快）

```python
model = AutoGPTQForCausalLM.from_quantized(
    model_name,
    device="cuda:0",
    use_exllama=True,      # 使用 ExLlamaV2
    exllama_config={"version": 2}
)
```

**性能**：比 Triton 快 1.5-2 倍

### Marlin（Ampere+ GPU）

```python
# 使用 Marlin 格式量化
config = BaseQuantizeConfig(
    bits=4,
    group_size=128,
    desc_act=False  # Marlin 必须设为 False
)

model.quantize(calibration_data, use_marlin=True)

# 使用 Marlin 加载
model = AutoGPTQForCausalLM.from_quantized(
    model_name,
    device="cuda:0",
    use_marlin=True  # 在 A100/H100 上快 2 倍
)
```

**要求**：
- NVIDIA Ampere 或更新架构（A100、H100、RTX 40xx）
- 计算能力 ≥ 8.0

### Triton（仅限 Linux）

```python
model = AutoGPTQForCausalLM.from_quantized(
    model_name,
    device="cuda:0",
    use_triton=True  # 仅限 Linux
)
```

**性能**：比 CUDA 后端快 1.2-1.5 倍

## 与 transformers 集成

### 直接使用 transformers

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

# 加载量化模型（transformers 自动检测 GPTQ）
model = AutoModelForCausalLM.from_pretrained(
    "TheBloke/Llama-2-13B-Chat-GPTQ",
    device_map="auto",
    trust_remote_code=False
)

tokenizer = AutoTokenizer.from_pretrained("TheBloke/Llama-2-13B-Chat-GPTQ")

# 像使用任何 transformers 模型一样使用
inputs = tokenizer("Hello", return_tensors="pt").to("cuda")
outputs = model.generate(**inputs, max_new_tokens=100)
```

### QLoRA 微调（GPTQ + LoRA）

```python
from transformers import AutoModelForCausalLM
from peft import prepare_model_for_kbit_training, LoraConfig, get_peft_model

# 加载 GPTQ 模型
model = AutoModelForCausalLM.from_pretrained(
    "TheBloke/Llama-2-7B-GPTQ",
    device_map="auto"
)

# 准备 LoRA 训练
model = prepare_model_for_kbit_training(model)

# LoRA 配置
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

# 添加 LoRA 适配器
model = get_peft_model(model, lora_config)

# 微调（内存高效！）
# 70B 模型可在单张 A100 80GB 上训练
```

## 性能基准测试

### 内存压缩

| 模型 | FP16 | GPTQ 4 位 | 压缩比 |
|-------|------|------------|-----------|
| Llama 2-7B | 14 GB | 3.5 GB | 4× |
| Llama 2-13B | 26 GB | 6.5 GB | 4× |
| Llama 2-70B | 140 GB | 35 GB | 4× |
| Llama 3-405B | 810 GB | 203 GB | 4× |

**可实现**：
- 70B 模型在单张 A100 80GB 上运行（FP16 需 2 张 A100）
- 405B 模型在 3 张 A100 80GB 上运行（FP16 需 11 张 A100）
- 13B 模型在 RTX 4090 24GB 上运行（FP16 会 OOM）

### 推理速度（Llama 2-7B，A100）

| 精度 | Tokens/秒 | 相比 FP16 |
|-----------|------------|---------|
| FP16 | 25 tok/s | 1× |
| GPTQ 4 位 (CUDA) | 85 tok/s | 3.4× |
| GPTQ 4 位 (ExLlama) | 105 tok/s | 4.2× |
| GPTQ 4 位 (Marlin) | 120 tok/s | 4.8× |

### 精度（WikiText-2 困惑度）

| 模型 | FP16 | GPTQ 4 位 (g=128) | 下降幅度 |
|-------|------|---------------------|-------------|
| Llama 2-7B | 5.47 | 5.55 | +1.5% |
| Llama 2-13B | 4.88 | 4.95 | +1.4% |
| Llama 2-70B | 3.32 | 3.38 | +1.8% |

**卓越的质量保持** - 下降幅度不到 2%！

## 常见模式

### 多 GPU 部署

```python
# 自动设备映射
model = AutoGPTQForCausalLM.from_quantized(
    "TheBloke/Llama-2-70B-GPTQ",
    device_map="auto",  # 自动跨 GPU 分配
    max_memory={0: "40GB", 1: "40GB"}  # 限制每张 GPU
)

# 手动设备映射
device_map = {
    "model.embed_tokens": 0,
    "model.layers.0-39": 0,  # 前 40 层在 GPU 0
    "model.layers.40-79": 1,  # 后 40 层在 GPU 1
    "model.norm": 1,
    "lm_head": 1
}

model = AutoGPTQForCausalLM.from_quantized(
    model_name,
    device_map=device_map
)
```

### CPU 卸载

```python
# 将部分层卸载到 CPU（适用于超大模型）
model = AutoGPTQForCausalLM.from_quantized(
    "TheBloke/Llama-2-405B-GPTQ",
    device_map="auto",
    max_memory={
        0: "80GB",  # GPU 0
        1: "80GB",  # GPU 1
        2: "80GB",  # GPU 2
        "cpu": "200GB"  # 溢出部分卸载到 CPU
    }
)
```

### 批量推理

```python
# 高效处理多个提示词
prompts = [
    "Explain AI",
    "Explain ML",
    "Explain DL"
]

inputs = tokenizer(prompts, return_tensors="pt", padding=True).to("cuda")

outputs = model.generate(
    **inputs,
    max_new_tokens=100,
    pad_token_id=tokenizer.eos_token_id
)

for i, output in enumerate(outputs):
    print(f"提示词 {i}: {tokenizer.decode(output)}")
```

## 查找预量化模型

**HuggingFace 上的 TheBloke**：
- https://huggingface.co/TheBloke
- 1000+ 个 GPTQ 格式模型
- 多种分组大小（32、128）
- CUDA 和 Marlin 格式均有

**搜索**：
```bash
# 在 HuggingFace 上查找 GPTQ 模型
https://huggingface.co/models?library=gptq
```

**下载**：
```python
from auto_gptq import AutoGPTQForCausalLM

# 自动从 HuggingFace 下载
model = AutoGPTQForCausalLM.from_quantized(
    "TheBloke/Llama-2-70B-Chat-GPTQ",
    device="cuda:0"
)
```

## 支持的模型

- **LLaMA 系列**：Llama 2、Llama 3、Code Llama
- **Mistral**：Mistral 7B、Mixtral 8x7B、8x22B
- **Qwen**：Qwen、Qwen2、QwQ
- **DeepSeek**：V2、V3
- **Phi**：Phi-2、Phi-3
- **Yi、Falcon、BLOOM、OPT**
- **HuggingFace 上 100+ 个模型**

## 参考资料

- **[校准指南](references/calibration.md)** - 数据集选择、量化流程、质量优化
- **[集成指南](references/integration.md)** - Transformers、PEFT、vLLM、TensorRT-LLM
- **[故障排除](references/troubleshooting.md)** - 常见问题、性能优化

## 资源

- **GitHub**: https://github.com/AutoGPTQ/AutoGPTQ
- **论文**: GPTQ: Accurate Post-Training Quantization (arXiv:2210.17323)
- **模型**: https://huggingface.co/models?library=gptq
- **Discord**: https://discord.gg/autogptq


