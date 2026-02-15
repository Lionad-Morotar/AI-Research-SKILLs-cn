# 内存优化

bitsandbytes 的 CPU 卸载、梯度检查点、内存分析和高级内存节省策略完整指南。

## 概述

用于适配大型模型的内存优化技术：
- **量化**: 50-75% 减少（在其他文档中介绍）
- **CPU 卸载**: 将权重移至 CPU/磁盘
- **梯度检查点**: 用计算换内存
- **优化器策略**: 8 位、分页优化器
- **混合精度**: FP16/BF16 训练

## CPU 卸载

### 基本 CPU 卸载

将模型部分移至 CPU RAM 以便在不使用时释放 GPU。

```python
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
import torch

config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16
)

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-70b-hf",
    quantization_config=config,
    device_map="auto",  # 自动设备放置
    max_memory={0: "40GB", "cpu": "100GB"}  # 40GB GPU, 100GB CPU
)
```

**工作原理**：
- 权重存储在 CPU 上
- 仅在计算需要时移至 GPU
- 由 `accelerate` 自动管理

**权衡**: 速度慢约 5-10 倍，但可以运行更大的模型

### 多 GPU 卸载

跨多个 GPU + CPU 分发：

```python
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-405b-hf",
    quantization_config=config,
    device_map="auto",
    max_memory={
        0: "70GB",   # GPU 0
        1: "70GB",   # GPU 1
        2: "70GB",   # GPU 2
        3: "70GB",   # GPU 3
        "cpu": "200GB"  # CPU RAM
    }
)
```

**结果**: 405B 模型（4 位 ≈ 200GB）适配 4×80GB GPU + CPU

### 磁盘卸载

对于连 CPU RAM 都不够大的模型：

```python
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-405b-hf",
    quantization_config=config,
    device_map="auto",
    offload_folder="./offload",  # 磁盘卸载目录
    offload_state_dict=True,
    max_memory={0: "40GB", "cpu": "50GB"}
)
```

**权衡**: 极慢（约 100 倍），但能工作

### 手动设备映射

精确控制：

```python
device_map = {
    "model.embed_tokens": 0,  # GPU 0
    "model.layers.0": 0,
    "model.layers.1": 0,
    # ...
    "model.layers.40": 1,  # GPU 1
    "model.layers.41": 1,
    # ...
    "model.layers.79": "cpu",  # CPU
    "model.norm": "cpu",
    "lm_head": "cpu"
}

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-70b-hf",
    quantization_config=config,
    device_map=device_map
)
```

## 梯度检查点

在反向传播期间重新计算激活值而非存储它们。

### 为 HuggingFace 模型启用

```python
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-13b-hf",
    quantization_config=config
)

# 启用梯度检查点
model.gradient_checkpointing_enable()
```

**内存节省**: 约 30-50% 激活内存
**代价**: 训练速度慢约 20%

### 与 QLoRA 配合使用

```python
from peft import prepare_model_for_kbit_training

# 在准备训练之前启用梯度检查点
model.gradient_checkpointing_enable()
model = prepare_model_for_kbit_training(
    model,
    use_gradient_checkpointing=True
)
```

### 配置检查点频率

```python
# 每层检查点（最大内存节省）
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
```

### 内存分解

示例：Llama 2 13B 前向传播

| 组件 | 无检查点 | 有检查点 |
|-----------|----------------------|-------------------|
| 模型权重 | 26 GB | 26 GB |
| 激活值 | 12 GB | **3 GB** |
| 梯度 | 26 GB | 26 GB |
| 优化器 | 52 GB | 52 GB |
| **总计** | 116 GB | **107 GB** |

**节省**: 13B 模型约 9GB

## 8 位优化器

使用 8 位优化器状态而非 32 位。

### 标准 AdamW 内存

```
优化器内存 = 2 × 模型参数 × 4 字节 (FP32)
                 = 8 × 模型参数

示例 (Llama 2 70B):
= 8 × 70B = 560 GB
```

### 8 位 AdamW 内存

```
优化器内存 = 2 × 模型参数 × 1 字节 (INT8)
                 = 2 × 模型参数

示例 (Llama 2 70B):
= 2 × 70B = 140 GB

节省: 420 GB (减少 75%！)
```

### 在 Transformers 中启用

```python
from transformers import TrainingArguments

training_args = TrainingArguments(
    output_dir="./output",
    per_device_train_batch_size=4,
    optim="paged_adamw_8bit",  # 8 位优化器
    learning_rate=2e-4
)
```

### 可用的 8 位优化器

| 优化器 | 名称 | 用例 |
|-----------|------|----------|
| AdamW 8-bit | `adamw_8bit` | 通用训练 |
| Paged AdamW 8-bit | `paged_adamw_8bit` | **推荐**（防止 OOM） |
| Paged AdamW 32-bit | `paged_adamw_32bit` | 需要高精度 |

**推荐**: 始终使用 `paged_adamw_8bit`

### 手动使用

```python
import bitsandbytes as bnb

optimizer = bnb.optim.PagedAdamW8bit(
    model.parameters(),
    lr=1e-4,
    betas=(0.9, 0.999),
    eps=1e-8
)
```

## 分页优化器

分页优化器使用统一内存（GPU + CPU）来防止 OOM。

### 工作原理

- 优化器状态存储在分页内存中
- 页面根据需要在 GPU 和 CPU 之间交换
- 防止硬性 OOM 崩溃

### 配置

```python
from transformers import TrainingArguments

training_args = TrainingArguments(
    optim="paged_adamw_8bit",  # 启用分页
    # 分页自动发生
)
```

### 优势

✅ 无硬性 OOM（优雅降级）
✅ 支持更大批大小
✅ 与 8 位结合实现最大节省

### 性能

**速度**: 比标准优化器慢约 5-10%
**内存**: 实际无限制（使用 CPU + 交换）

## 混合精度训练

使用较低精度实现更快训练和更少内存。

### BF16 训练（推荐）

```python
training_args = TrainingArguments(
    bf16=True,  # BFloat16 训练
    bf16_full_eval=True
)
```

**要求**: Ampere+ GPU（A100、H100、RTX 3090+）

**优势**：
- 训练快 2 倍
- 激活内存减少 50%
- 比 FP16 更稳定

### FP16 训练

```python
training_args = TrainingArguments(
    fp16=True,  # Float16 训练
    fp16_full_eval=True
)
```

**要求**: Volta+ GPU（V100、A100、RTX 2080+）

**优势**：
- 训练快 2 倍
- 激活内存减少 50%
- 比 BF16 稍不稳定

### 精度对比

| 精度 | 速度 | 内存 | 稳定性 | 用例 |
|-----------|-------|--------|-----------|----------|
| FP32 | 1× | 100% | 最佳 | 调试 |
| BF16 | 2× | 50% | 良好 | **推荐** |
| FP16 | 2× | 50% | 一般 | 仅 V100 |

## 完整内存优化栈

### 最大优化（单卡 A100 80GB 上的 Llama 2 70B）

```python
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import torch

# 步骤 1：4 位量化
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True
)

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-70b-hf",
    quantization_config=bnb_config,
    device_map="auto",
    max_memory={0: "70GB", "cpu": "100GB"}  # 如需要 CPU 卸载
)

# 步骤 2：梯度检查点
model.gradient_checkpointing_enable()

# 步骤 3：准备训练
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

# 步骤 4：LoRA 适配器
lora_config = LoraConfig(
    r=16,  # 较低秩以节省内存
    lora_alpha=32,
    target_modules="all-linear",
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)

# 步骤 5：训练参数
training_args = TrainingArguments(
    output_dir="./output",
    per_device_train_batch_size=1,  # 小批次
    gradient_accumulation_steps=16,  # 有效批次 = 16
    bf16=True,  # 混合精度
    optim="paged_adamw_8bit",  # 8 位优化器
    max_grad_norm=0.3,
    learning_rate=2e-4
)

# 内存使用: ~75GB（适配 A100 80GB！）
```

### 内存分解

| 组件 | 内存 |
|-----------|--------|
| 模型（4 位） | 35 GB |
| LoRA 适配器 | 0.5 GB |
| 激活值（有检查点） | 8 GB |
| 梯度 | 0.5 GB |
| 优化器（8 位分页） | 1 GB |
| 批次缓冲 | 10 GB |
| CUDA 开销 | 5 GB |
| **总计** | **~75 GB** |

## 内存分析

### PyTorch 内存分析器

```python
import torch

# 开始分析
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

# 您的代码
model = AutoModelForCausalLM.from_pretrained(...)
model.generate(...)

# 检查内存
print(f"已分配: {torch.cuda.memory_allocated()/1e9:.2f} GB")
print(f"峰值: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
print(f"已缓存: {torch.cuda.memory_reserved()/1e9:.2f} GB")
```

### 详细内存摘要

```python
print(torch.cuda.memory_summary())
```

输出:
```
|===========================================================================|
|                  PyTorch CUDA 内存摘要                                    |
|---------------------------------------------------------------------------|
| 指标           | 当前使用 | 峰值使用 | 总分配 | 总释放           |
|---------------------------------------------------------------------------|
| 已分配内存 | 45.2 GB   | 52.3 GB    | 156.8 GB  | 111.6 GB        |
| 活跃内存    | 45.2 GB   | 52.3 GB    | 156.8 GB  | 111.6 GB        |
| GPU 保留     | 46.0 GB   | 54.0 GB    | 54.0 GB   | 8.0 GB          |
|===========================================================================|
```

### 训练期间跟踪内存

```python
from transformers import TrainerCallback

class MemoryCallback(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % 10 == 0:
            allocated = torch.cuda.memory_allocated() / 1e9
            reserved = torch.cuda.memory_reserved() / 1e9
            print(f"步骤 {state.global_step}: {allocated:.2f}GB 已分配, {reserved:.2f}GB 已保留")

trainer = Trainer(
    model=model,
    args=training_args,
    callbacks=[MemoryCallback()]
)
```

## OOM 故障排除

### 诊断步骤

1. **检查当前内存**:
   ```python
   print(torch.cuda.memory_summary())
   ```

2. **尝试更小批次**:
   ```python
   per_device_train_batch_size=1
   ```

3. **启用梯度检查点**:
   ```python
   model.gradient_checkpointing_enable()
   ```

4. **使用 8 位优化器**:
   ```python
   optim="paged_adamw_8bit"
   ```

5. **添加 CPU 卸载**:
   ```python
   max_memory={0: "70GB", "cpu": "100GB"}
   ```

6. **降低 LoRA 秩**:
   ```python
   r=8  # 代替 16
   ```

### 紧急：最后手段

```python
# 绝对最小内存配置
model = AutoModelForCausalLM.from_pretrained(
    "model-name",
    quantization_config=BitsAndBytesConfig(load_in_4bit=True),
    device_map="auto",
    max_memory={0: "20GB", "cpu": "200GB"},
    offload_folder="./offload"
)

model.gradient_checkpointing_enable()

training_args = TrainingArguments(
    per_device_train_batch_size=1,
    gradient_accumulation_steps=64,
    bf16=True,
    optim="paged_adamw_8bit"
)
```

**结果**: 极慢但可能能工作

## 最佳实践

1. **从量化开始**: 4 位节省 75%
2. **添加梯度检查点**: 节省 30-50% 激活内存
3. **使用 8 位优化器**: 节省 75% 优化器内存
4. **启用混合精度**: 节省 50% 激活内存
5. **仅在需要时 CPU 卸载**: 慢但支持更大模型
6. **定期分析**: 识别内存瓶颈
7. **用小批次测试**: 开发期间防止 OOM

## 内存估算公式

```
总内存 = 模型 + 激活值 + 梯度 + 优化器 + 缓冲区

模型 = 参数 × 每参数字节数
激活值 = 批次 × 序列长度 × 隐藏层 × 层数 × 每激活值字节数
梯度 = 参数 × 每梯度字节数
优化器 = 参数 × 优化器系数 × 字节数
缓冲区 = 2-5 GB (CUDA 开销)
```

**使用所有优化**:
```
模型 = 参数 × 0.5 (4 位)
激活值 = 激活值 × 0.3 (检查点 + BF16)
梯度 = 参数 × 0.5 (仅 LoRA)
优化器 = 参数 × 2 (8 位)
```

## 参考资料

- PyTorch 内存管理: https://pytorch.org/docs/stable/notes/cuda.html
- Accelerate device_map: https://huggingface.co/docs/accelerate/usage_guides/big_modeling
- 梯度检查点: https://pytorch.org/docs/stable/checkpoint.html
- bitsandbytes 优化器: https://github.com/bitsandbytes-foundation/bitsandbytes#optimizer
