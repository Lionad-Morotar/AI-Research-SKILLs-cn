---
name: quantizing-models-bitsandbytes
description: 将大语言模型量化为8位或4位，可减少50-75%的内存占用，且精度损失极小。适用于GPU内存受限、需要加载更大模型或希望加快推理速度的场景。支持INT8、NF4、FP4格式，QLoRA训练和8位优化器。与HuggingFace Transformers兼容。
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [Optimization, Bitsandbytes, Quantization, 8-Bit, 4-Bit, Memory Optimization, QLoRA, NF4, INT8, HuggingFace, Efficient Inference]
dependencies: [bitsandbytes, transformers, accelerate, torch]
---

# bitsandbytes - 大语言模型量化

## 快速开始

bitsandbytes 可将大语言模型内存减少50%（8位）或75%（4位），精度损失小于1%。

**安装**：
```bash
pip install bitsandbytes transformers accelerate
```

**8位量化**（减少50%内存）：
```python
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

config = BitsAndBytesConfig(load_in_8bit=True)
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    quantization_config=config,
    device_map="auto"
)

# 内存：14GB → 7GB
```

**4位量化**（减少75%内存）：
```python
config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16
)
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    quantization_config=config,
    device_map="auto"
)

# 内存：14GB → 3.5GB
```

## 常用工作流

### 工作流 1：在有限GPU内存中加载大模型

复制此清单：

```
量化加载：
- [ ] 步骤 1：计算内存需求
- [ ] 步骤 2：选择量化级别（4位或8位）
- [ ] 步骤 3：配置量化
- [ ] 步骤 4：加载并验证模型
```

**步骤 1：计算内存需求**

估算模型内存：
```
FP16内存 (GB) = 参数量 × 2字节 / 1e9
INT8内存 (GB) = 参数量 × 1字节 / 1e9
INT4内存 (GB) = 参数量 × 0.5字节 / 1e9

示例（Llama 2 7B）：
FP16: 7B × 2 / 1e9 = 14 GB
INT8: 7B × 1 / 1e9 = 7 GB
INT4: 7B × 0.5 / 1e9 = 3.5 GB
```

**步骤 2：选择量化级别**

| GPU显存 | 模型大小 | 推荐方案 |
|----------|------------|-------------|
| 8 GB | 3B | 4位 |
| 12 GB | 7B | 4位 |
| 16 GB | 7B | 8位或4位 |
| 24 GB | 13B | 8位或70B 4位 |
| 40+ GB | 70B | 8位 |

**步骤 3：配置量化**

8位配置（精度更高）：
```python
from transformers import BitsAndBytesConfig
import torch

config = BitsAndBytesConfig(
    load_in_8bit=True,
    llm_int8_threshold=6.0,  # 离群值阈值
    llm_int8_has_fp16_weight=False
)
```

4位配置（最大内存节省）：
```python
config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,  # 以FP16计算
    bnb_4bit_quant_type="nf4",  # NormalFloat4（推荐）
    bnb_4bit_use_double_quant=True  # 嵌套量化
)
```

**步骤 4：加载并验证模型**

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-13b-hf",
    quantization_config=config,
    device_map="auto",  # 自动设备分配
    torch_dtype=torch.float16
)

tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-13b-hf")

# 测试推理
inputs = tokenizer("Hello, how are you?", return_tensors="pt").to("cuda")
outputs = model.generate(**inputs, max_length=50)
print(tokenizer.decode(outputs[0]))

# 检查内存
import torch
print(f"已分配内存: {torch.cuda.memory_allocated()/1e9:.2f}GB")
```

### 工作流 2：使用QLoRA微调（4位训练）

QLoRA可以在消费级GPU上微调大模型。

复制此清单：

```
QLoRA微调：
- [ ] 步骤 1：安装依赖
- [ ] 步骤 2：配置4位基础模型
- [ ] 步骤 3：添加LoRA适配器
- [ ] 步骤 4：使用标准Trainer训练
```

**步骤 1：安装依赖**

```bash
pip install bitsandbytes transformers peft accelerate datasets
```

**步骤 2：配置4位基础模型**

```python
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
import torch

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True
)

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    quantization_config=bnb_config,
    device_map="auto"
)
```

**步骤 3：添加LoRA适配器**

```python
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# 为训练准备模型
model = prepare_model_for_kbit_training(model)

# 配置LoRA
lora_config = LoraConfig(
    r=16,  # LoRA秩
    lora_alpha=32,  # LoRA alpha
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

# 添加LoRA适配器
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# 输出: trainable params: 4.2M || all params: 6.7B || trainable%: 0.06%
```

**步骤 4：使用标准Trainer训练**

```python
from transformers import Trainer, TrainingArguments

training_args = TrainingArguments(
    output_dir="./qlora-output",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    num_train_epochs=3,
    learning_rate=2e-4,
    fp16=True,
    logging_steps=10,
    save_strategy="epoch"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    tokenizer=tokenizer
)

trainer.train()

# 保存LoRA适配器（仅约20MB）
model.save_pretrained("./qlora-adapters")
```

### 工作流 3：8位优化器实现内存高效训练

使用8位Adam/AdamW可减少75%的优化器内存。

```
8位优化器设置：
- [ ] 步骤 1：替换标准优化器
- [ ] 步骤 2：配置训练
- [ ] 步骤 3：监控内存节省
```

**步骤 1：替换标准优化器**

```python
import bitsandbytes as bnb
from transformers import Trainer, TrainingArguments

# 替代 torch.optim.AdamW
model = AutoModelForCausalLM.from_pretrained("model-name")

training_args = TrainingArguments(
    output_dir="./output",
    per_device_train_batch_size=8,
    optim="paged_adamw_8bit",  # 8位优化器
    learning_rate=5e-5
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset
)

trainer.train()
```

**手动使用优化器**：
```python
import bitsandbytes as bnb

optimizer = bnb.optim.AdamW8bit(
    model.parameters(),
    lr=1e-4,
    betas=(0.9, 0.999),
    eps=1e-8
)

# 训练循环
for batch in dataloader:
    loss = model(**batch).loss
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
```

**步骤 2：配置训练**

内存对比：
```
标准AdamW优化器内存 = 模型参数 × 8字节（状态）
8位AdamW内存 = 模型参数 × 2字节
节省 = 75%优化器内存

示例（Llama 2 7B）：
标准：7B × 8 = 56 GB
8位：7B × 2 = 14 GB
节省：42 GB
```

**步骤 3：监控内存节省**

```python
import torch

before = torch.cuda.memory_allocated()

# 训练步骤
optimizer.step()

after = torch.cuda.memory_allocated()
print(f"使用内存: {(after-before)/1e9:.2f}GB")
```

## 何时使用与替代方案

**使用bitsandbytes的场景：**
- GPU内存受限（需要加载更大模型）
- 使用QLoRA训练（单GPU微调70B模型）
- 仅推理（减少50-75%内存）
- 使用HuggingFace Transformers
- 可接受0-2%的精度下降

**替代方案：**
- **GPTQ/AWQ**：生产环境部署（推理速度比bitsandbytes更快）
- **GGUF**：CPU推理（llama.cpp）
- **FP8**：H100 GPU（硬件FP8更快）
- **全精度**：精度至关重要且内存不受限

## 常见问题

**问题：加载时出现CUDA错误**

安装匹配的CUDA版本：
```bash
# 检查CUDA版本
nvcc --version

# 安装匹配的bitsandbytes
pip install bitsandbytes --no-cache-dir
```

**问题：模型加载缓慢**

对大模型使用CPU卸载：
```python
model = AutoModelForCausalLM.from_pretrained(
    "model-name",
    quantization_config=config,
    device_map="auto",
    max_memory={0: "20GB", "cpu": "30GB"}  # 卸载到CPU
)
```

**问题：精度低于预期**

尝试使用8位替代4位：
```python
config = BitsAndBytesConfig(load_in_8bit=True)
# 8位精度损失<0.5%，而4位为1-2%
```

或使用带双重量化的NF4：
```python
config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",  # 比fp4更好
    bnb_4bit_use_double_quant=True  # 额外精度
)
```

**问题：即使使用4位仍然OOM**

启用CPU卸载：
```python
model = AutoModelForCausalLM.from_pretrained(
    "model-name",
    quantization_config=config,
    device_map="auto",
    offload_folder="offload",  # 磁盘卸载
    offload_state_dict=True
)
```

## 进阶主题

**QLoRA训练指南**：完整的微调工作流、超参数调优和多GPU训练，请参阅 [references/qlora-training.md](references/qlora-training.md)。

**量化格式**：INT8、NF4、FP4对比，双重量化和自定义量化配置，请参阅 [references/quantization-formats.md](references/quantization-formats.md)。

**内存优化**：CPU卸载策略、梯度检查点和内存分析，请参阅 [references/memory-optimization.md](references/memory-optimization.md)。

## 硬件要求

- **GPU**：NVIDIA，计算能力7.0+（Turing、Ampere、Hopper）
- **显存**：取决于模型和量化方式
  - 4位 Llama 2 7B：4GB
  - 4位 Llama 2 13B：8GB
  - 4位 Llama 2 70B：24GB
- **CUDA**：11.1+（推荐12.0+）
- **PyTorch**：2.0+

**支持平台**：NVIDIA GPU（主要）、AMD ROCm、Intel GPU（实验性）

## 资源

- GitHub: https://github.com/bitsandbytes-foundation/bitsandbytes
- HuggingFace文档: https://huggingface.co/docs/transformers/quantization/bitsandbytes
- QLoRA论文: "QLoRA: Efficient Finetuning of Quantized LLMs" (2023)
- LLM.int8()论文: "LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale" (2022)



