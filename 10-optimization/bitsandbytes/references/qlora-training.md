# QLoRA 训练

使用 4 位量化与 QLoRA（量化低秩适应）微调大语言模型的完整指南。

## 概述

QLoRA 通过以下方式在消费级 GPU 上实现 70B+ 参数模型的微调：
- 以 4 位加载基础模型（减少 75% 内存）
- 仅训练小型 LoRA 适配器（约 20MB）
- 保持接近全精度的质量

**内存节省**：
- Llama 2 70B: 140GB → 35GB（4 位）+ 20MB（LoRA）= **总共 35GB**
- 可适配单卡 A100 80GB！

**精度**: 与全量微调相比下降 <1%

## 快速开始

### 基本 QLoRA 微调

```python
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import torch

# 步骤 1：以 4 位加载模型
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
    torch_dtype=torch.bfloat16
)

# 步骤 2：准备 k 位训练
model = prepare_model_for_kbit_training(model)

# 步骤 3：添加 LoRA 适配器
lora_config = LoraConfig(
    r=64,
    lora_alpha=16,
    target_modules="all-linear",
    lora_dropout=0.1,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# 可训练参数: 335M || 所有参数: 70B || 可训练%: 0.48%

# 步骤 4：训练
from trl import SFTTrainer

training_args = TrainingArguments(
    output_dir="./qlora-70b",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    num_train_epochs=3,
    learning_rate=2e-4,
    bf16=True,
    optim="paged_adamw_8bit",
    logging_steps=10,
    save_strategy="epoch"
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    tokenizer=tokenizer
)

trainer.train()
```

## 完整训练工作流

### 工作流 1：单 GPU 训练（消费级 GPU）

在 RTX 4090（24GB）上训练 Llama 2 13B。

**步骤 1：准备数据集**

```python
from datasets import load_dataset

# 加载指令数据集
dataset = load_dataset("timdettmers/openassistant-guanaco")

# 格式化为指令微调
def format_instruction(example):
    return {
        "text": f"### Human: {example['text']}\n### Assistant: {example['output']}"
    }

dataset = dataset.map(format_instruction)
```

**步骤 2：配置量化**

```python
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,  # BF16 用于稳定性
    bnb_4bit_quant_type="nf4",  # NormalFloat4（推荐）
    bnb_4bit_use_double_quant=True  # 嵌套量化
)
```

**步骤 3：加载并准备模型**

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-13b-hf",
    quantization_config=bnb_config,
    device_map="auto"
)

tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-13b-hf")
tokenizer.pad_token = tokenizer.eos_token

# 启用梯度检查点（进一步节省内存）
model.gradient_checkpointing_enable()
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
```

**步骤 4：配置 LoRA**

```python
from peft import LoraConfig

lora_config = LoraConfig(
    r=16,  # LoRA 秩（更低 = 更少内存）
    lora_alpha=32,  # 缩放因子
    target_modules="all-linear",  # 应用于所有线性层
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)
```

**步骤 5：训练**

```python
training_args = TrainingArguments(
    output_dir="./qlora-13b-results",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,  # 有效批次 = 16
    warmup_steps=100,
    num_train_epochs=1,
    learning_rate=2e-4,
    bf16=True,
    logging_steps=10,
    save_strategy="steps",
    save_steps=100,
    eval_strategy="steps",
    eval_steps=100,
    optim="paged_adamw_8bit",  # 8 位优化器
    max_grad_norm=0.3,
    max_steps=1000
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    tokenizer=tokenizer,
    max_seq_length=512
)

trainer.train()
```

**内存使用**: RTX 4090（24GB）上约 18GB

### 工作流 2：多 GPU 训练（FSDP + QLoRA）

在 8×A100（每卡 80GB）上训练 Llama 2 70B。

**步骤 1：配置 FSDP 兼容量化**

```python
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_storage=torch.bfloat16  # 对 FSDP 至关重要！
)
```

**重要**: `bnb_4bit_quant_storage=torch.bfloat16` 确保 4 位层以与常规层相同的方式包装，以便 FSDP 分片。

**步骤 2：使用 accelerate 启动**

创建 `fsdp_config.yaml`:
```yaml
compute_environment: LOCAL_MACHINE
distributed_type: FSDP
fsdp_config:
  fsdp_auto_wrap_policy: TRANSFORMER_BASED_WRAP
  fsdp_backward_prefetch_policy: BACKWARD_PRE
  fsdp_forward_prefetch: true
  fsdp_sharding_strategy: 1  # FULL_SHARD
  fsdp_state_dict_type: SHARDED_STATE_DICT
  fsdp_transformer_layer_cls_to_wrap: LlamaDecoderLayer
mixed_precision: bf16
num_processes: 8
```

**启动训练**:
```bash
accelerate launch --config_file fsdp_config.yaml train_qlora.py
```

**train_qlora.py**:
```python
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-70b-hf",
    quantization_config=bnb_config,
    torch_dtype=torch.bfloat16
)

# 其余与单 GPU 工作流相同
model = prepare_model_for_kbit_training(model)
model = get_peft_model(model, lora_config)

trainer = SFTTrainer(...)
trainer.train()
```

**每 GPU 内存**: 约 40GB（70B 模型在 8 个 GPU 上分片）

### 工作流 3：超大型模型（405B）

在 8×H100（每卡 80GB）上训练 Llama 3.1 405B。

**要求**：
- 8×H100 80GB GPU
- 256GB+ 系统内存
- FSDP + QLoRA

**配置**:
```python
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_storage=torch.bfloat16
)

lora_config = LoraConfig(
    r=32,  # 405B 用更高秩
    lora_alpha=64,
    target_modules="all-linear",
    lora_dropout=0.1,
    bias="none",
    task_type="CAUSAL_LM"
)

training_args = TrainingArguments(
    per_device_train_batch_size=1,  # 小批次
    gradient_accumulation_steps=32,  # 有效批次 = 256
    learning_rate=1e-4,  # 大模型用更低学习率
    bf16=True,
    optim="paged_adamw_8bit",
    gradient_checkpointing=True
)
```

**每 GPU 内存**: 约 70GB（405B 以 4 位 / 8 个 GPU）

## 超参数调优

### LoRA 秩（r）

控制适配器容量：

| 模型大小 | 推荐 r | 可训练参数 | 用例 |
|------------|---------------|------------------|----------|
| 7B | 8-16 | ~4M | 简单任务 |
| 13B | 16-32 | ~8M | 通用微调 |
| 70B | 32-64 | ~80M | 复杂任务 |
| 405B | 64-128 | ~300M | 最大容量 |

**权衡**: 更高的 r = 更多容量但更多内存和更慢的训练

### LoRA Alpha

LoRA 更新的缩放因子：

```python
effective_learning_rate = learning_rate * (lora_alpha / r)
```

**推荐**: `lora_alpha = 2 × r`
- r=16 → alpha=32
- r=64 → alpha=128

### 目标模块

**选项**：
- `"all-linear"`: 所有线性层（QLoRA 推荐）
- `["q_proj", "v_proj"]`: 仅注意力（最小）
- `["q_proj", "k_proj", "v_proj", "o_proj"]`: 所有注意力
- `["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]`: 注意力 + FFN

**权衡**: 更多模块 = 更好性能但更多内存

### 学习率

| 模型大小 | 推荐学习率 |
|------------|----------------|
| 7-13B | 2e-4 到 3e-4 |
| 70B | 1e-4 到 2e-4 |
| 405B | 5e-5 到 1e-4 |

**规则**: 更大的模型需要更低的学习率

### 批大小

```python
effective_batch_size = per_device_batch_size × gradient_accumulation_steps × num_gpus
```

**推荐有效批大小**：
- 指令微调: 64-128
- 持续预训练: 256-512

### 量化数据类型

| 数据类型 | 速度 | 精度 | 用例 |
|-------|-------|----------|----------|
| `torch.float32` | 慢 | 最佳 | 调试 |
| `torch.bfloat16` | 快 | 良好 | **推荐** |
| `torch.float16` | 最快 | 有风险 | 可能有精度问题 |

## 高级技术

### 梯度检查点

通过重新计算激活值节省内存：

```python
model.gradient_checkpointing_enable()
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
```

**内存节省**: 约 30-40% 激活内存
**代价**: 训练慢约 20%

### 嵌套量化

量化量化常数：

```python
bnb_config = BitsAndBytesConfig(
    bnb_4bit_use_double_quant=True  # 启用嵌套量化
)
```

**内存节省**: 额外约 2-3% 减少
**精度**: 影响极小

### CPU 卸载

对于仍然无法适配的模型：

```python
model = AutoModelForCausalLM.from_pretrained(
    "model-name",
    quantization_config=bnb_config,
    device_map="auto",
    max_memory={0: "40GB", "cpu": "100GB"}
)
```

**权衡**: 更慢但支持更大模型

### 分页优化器

为优化器状态使用分页内存：

```python
training_args = TrainingArguments(
    optim="paged_adamw_8bit"  # 或 paged_adamw_32bit
)
```

**优势**: 防止优化器状态导致 OOM

## 部署

### 保存 LoRA 适配器

```python
# 仅保存适配器（约 20MB）
model.save_pretrained("./qlora-adapters")
tokenizer.save_pretrained("./qlora-adapters")
```

### 加载用于推理

```python
from peft import PeftModel

# 以 4 位加载基础模型
base_model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-70b-hf",
    quantization_config=bnb_config,
    device_map="auto"
)

# 加载适配器
model = PeftModel.from_pretrained(base_model, "./qlora-adapters")

# 推理
inputs = tokenizer("这里输入问题", return_tensors="pt").to("cuda")
outputs = model.generate(**inputs, max_length=200)
```

### 合并适配器（可选）

```python
# 将 LoRA 合并到基础权重
model = model.merge_and_unload()

# 保存合并后的模型
model.save_pretrained("./merged-model")
```

**注意**: 合并后的模型失去 4 位量化（回到 FP16/BF16）

## 故障排除

### 训练期间 OOM

1. 减小批大小:
   ```python
   per_device_train_batch_size=1
   ```

2. 增加梯度累积:
   ```python
   gradient_accumulation_steps=16
   ```

3. 降低 LoRA 秩:
   ```python
   r=8  # 代替 16
   ```

4. 启用梯度检查点

5. 使用 CPU 卸载

### 结果质量低

1. 增加 LoRA 秩:
   ```python
   r=64  # 代替 16
   ```

2. 训练更长时间:
   ```python
   num_train_epochs=3  # 代替 1
   ```

3. 使用更多目标模块:
   ```python
   target_modules="all-linear"
   ```

4. 检查学习率（尝试 1e-4 到 3e-4）

### 训练缓慢

1. 禁用梯度检查点（如果内存允许）

2. 增加批大小

3. 使用 BF16:
   ```python
   bf16=True
   ```

4. 使用分页优化器

## 最佳实践

1. **从小开始**: 在 70B 之前先在 7B 上测试
2. **监控损失**: 应稳定下降
3. **使用验证**: 跟踪评估损失以检测过拟合
4. **保存检查点**: 每 100-500 步
5. **记录超参数**: 以便复现
6. **测试推理**: 在完整训练前验证质量

## 示例：完整训练脚本

参见仓库中 `examples/qlora_training.py` 的完整工作示例。

## 参考资料

- QLoRA 论文: "QLoRA: Efficient Finetuning of Quantized LLMs" (Dettmers et al., 2023)
- bitsandbytes GitHub: https://github.com/bitsandbytes-foundation/bitsandbytes
- PEFT 文档: https://huggingface.co/docs/peft
- FSDP+QLoRA 指南: https://huggingface.co/blog/fsdp-qlora
