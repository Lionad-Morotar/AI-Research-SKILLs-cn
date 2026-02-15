# 训练配方

针对不同模型规模的 LoRA、QLoRA 和全量微调的完整超参数配置。

## 概述

LitGPT 在 `config_hub/finetune/` 中为各种模型架构和微调方法提供了优化的训练配置。

**核心配置文件**：
- `config_hub/finetune/*/lora.yaml` - LoRA 微调
- `config_hub/finetune/*/qlora.yaml` - 4 位量化 LoRA
- `config_hub/finetune/*/full.yaml` - 全量微调

## LoRA 微调配方

### TinyLlama 1.1B LoRA

**配置**：
```yaml
global_batch_size: 8
micro_batch_size: 8
lr_warmup_steps: 10
epochs: 3
max_seq_length: 512

# LoRA 专用
lora_r: 8
lora_alpha: 16
lora_dropout: 0.05
```

**命令**：
```bash
litgpt finetune_lora TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T \
  --data JSON \
  --data.json_path data/alpaca_sample.json \
  --train.global_batch_size 8 \
  --train.micro_batch_size 8 \
  --train.lr_warmup_steps 10 \
  --train.epochs 3 \
  --train.max_seq_length 512 \
  --lora_r 8 \
  --lora_alpha 16
```

**显存**：~4GB VRAM
**时间**：RTX 3090 上约 30 分钟

### Llama 2 7B LoRA

**配置**：
```yaml
global_batch_size: 8
micro_batch_size: 2
lr_warmup_steps: 10
epochs: 4
max_seq_length: 512

# LoRA 专用
lora_r: 8
lora_alpha: 16
lora_dropout: 0.05
```

**命令**：
```bash
litgpt finetune_lora meta-llama/Llama-2-7b-hf \
  --data JSON \
  --data.json_path data/alpaca.json \
  --train.global_batch_size 8 \
  --train.micro_batch_size 2 \
  --train.lr_warmup_steps 10 \
  --train.epochs 4 \
  --lora_r 8 \
  --lora_alpha 16
```

**显存**：~16GB VRAM
**梯度累积**：4 步（8 / 2）
**时间**：A100 上约 6 小时

### Llama 3 8B LoRA

**配置**：
```yaml
global_batch_size: 8
micro_batch_size: 1
lr_warmup_steps: 10
epochs: 2
max_seq_length: 512

# LoRA 专用
lora_r: 8
lora_alpha: 16
lora_dropout: 0.05
```

**命令**：
```bash
litgpt finetune_lora meta-llama/Llama-3.2-8B \
  --data JSON \
  --data.json_path data/custom_dataset.json \
  --train.global_batch_size 8 \
  --train.micro_batch_size 1 \
  --train.lr_warmup_steps 10 \
  --train.epochs 2 \
  --lora_r 8
```

**显存**：~20GB VRAM
**梯度累积**：8 步
**时间**：A100 上约 8 小时

### Mistral 7B LoRA

**配置**：
```yaml
global_batch_size: 8
micro_batch_size: 2
lr_warmup_steps: 10
epochs: 4
max_seq_length: 512

lora_r: 8
lora_alpha: 16
```

**命令**：
```bash
litgpt finetune_lora mistralai/Mistral-7B-v0.1 \
  --data JSON \
  --data.json_path data/alpaca.json \
  --train.global_batch_size 8 \
  --train.micro_batch_size 2 \
  --train.epochs 4 \
  --lora_r 8
```

**显存**：~16GB VRAM

### Phi-2 LoRA

**配置**：
```yaml
global_batch_size: 8
micro_batch_size: 4
lr_warmup_steps: 10
epochs: 1
max_seq_length: 512

lora_r: 8
lora_alpha: 16
```

**命令**：
```bash
litgpt finetune_lora microsoft/phi-2 \
  --data JSON \
  --data.json_path data/alpaca_sample.json \
  --train.global_batch_size 8 \
  --train.micro_batch_size 4 \
  --train.epochs 1 \
  --lora_r 8
```

**显存**：~8GB VRAM
**时间**：RTX 3090 上约 20 分钟

### Falcon 7B LoRA

**配置**：
```yaml
global_batch_size: 8
micro_batch_size: 1
lr_warmup_steps: 10
epochs: 4
max_seq_length: 512

lora_r: 8
lora_alpha: 16
```

**命令**：
```bash
litgpt finetune_lora tiiuae/falcon-7b \
  --data JSON \
  --data.json_path data/alpaca.json \
  --train.global_batch_size 8 \
  --train.micro_batch_size 1 \
  --train.epochs 4 \
  --lora_r 8
```

**显存**：~18GB VRAM

### Gemma 7B LoRA

**配置**：
```yaml
global_batch_size: 6
micro_batch_size: 1
lr_warmup_steps: 200
epochs: 2
max_seq_length: 512

lora_r: 8
lora_alpha: 16
```

**命令**：
```bash
litgpt finetune_lora google/gemma-7b \
  --data JSON \
  --data.json_path data/alpaca.json \
  --train.global_batch_size 6 \
  --train.micro_batch_size 1 \
  --train.lr_warmup_steps 200 \
  --train.epochs 2 \
  --lora_r 8
```

**显存**：~18GB VRAM
**注意**：需要更长的预热（200 步）以保持稳定性

## QLoRA 微调配方

QLoRA 使用 4 位量化，可减少约 75% 的显存占用。

### TinyLlama 1.1B QLoRA

**配置**：
```yaml
global_batch_size: 8
micro_batch_size: 8
lr_warmup_steps: 10
epochs: 3
max_seq_length: 512

lora_r: 8
lora_alpha: 16
quantize: "bnb.nf4"
```

**命令**：
```bash
litgpt finetune_lora TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T \
  --quantize bnb.nf4 \
  --data JSON \
  --data.json_path data/alpaca_sample.json \
  --train.global_batch_size 8 \
  --train.micro_batch_size 8 \
  --train.epochs 3 \
  --lora_r 8
```

**显存**：~2GB VRAM（减少 75%）

### Llama 2 7B QLoRA

**配置**：
```yaml
global_batch_size: 8
micro_batch_size: 2
lr_warmup_steps: 10
epochs: 4
max_seq_length: 512
min_lr: 6.0e-5

lora_r: 8
lora_alpha: 16
quantize: "bnb.nf4"
```

**命令**：
```bash
litgpt finetune_lora meta-llama/Llama-2-7b-hf \
  --quantize bnb.nf4 \
  --data JSON \
  --data.json_path data/alpaca.json \
  --train.global_batch_size 8 \
  --train.micro_batch_size 2 \
  --train.epochs 4 \
  --lora_r 8
```

**显存**：~6GB VRAM（适合消费级 GPU）

### Llama 3 8B QLoRA

**配置**：
```yaml
global_batch_size: 8
micro_batch_size: 2
lr_warmup_steps: 10
epochs: 2
max_seq_length: 512

lora_r: 8
lora_alpha: 16
quantize: "bnb.nf4"
```

**命令**：
```bash
litgpt finetune_lora meta-llama/Llama-3.2-8B \
  --quantize bnb.nf4 \
  --data JSON \
  --data.json_path data/custom_dataset.json \
  --train.global_batch_size 8 \
  --train.micro_batch_size 2 \
  --train.epochs 2 \
  --lora_r 8
```

**显存**：~8GB VRAM

### Mistral 7B QLoRA

**配置**：
```yaml
global_batch_size: 8
micro_batch_size: 2
lr_warmup_steps: 10
epochs: 4
max_seq_length: 512

lora_r: 8
lora_alpha: 16
quantize: "bnb.nf4"
```

**显存**：~6GB VRAM

### Phi-2 QLoRA

**配置**：
```yaml
global_batch_size: 8
micro_batch_size: 4
lr_warmup_steps: 10
epochs: 1
max_seq_length: 512

lora_r: 8
lora_alpha: 16
quantize: "bnb.nf4"
```

**显存**：~3GB VRAM

### Falcon 7B QLoRA

**配置**：
```yaml
global_batch_size: 8
micro_batch_size: 1
lr_warmup_steps: 10
epochs: 4
max_seq_length: 512

lora_r: 8
lora_alpha: 16
quantize: "bnb.nf4"
```

**显存**：~6GB VRAM

### Gemma 2B QLoRA

**配置**：
```yaml
global_batch_size: 6
micro_batch_size: 2
lr_warmup_steps: 200
epochs: 2
max_seq_length: 512

lora_r: 8
lora_alpha: 16
quantize: "bnb.nf4"
```

**显存**：~3GB VRAM

### Gemma 7B QLoRA

**配置**：
```yaml
global_batch_size: 6
micro_batch_size: 1
lr_warmup_steps: 200
epochs: 2
max_seq_length: 512

lora_r: 8
lora_alpha: 16
quantize: "bnb.nf4"
```

**显存**：~6GB VRAM

## 全量微调配方

全量微调更新所有模型参数（需要更多显存）。

### TinyLlama 1.1B 全量微调

**配置**：
```yaml
global_batch_size: 8
micro_batch_size: 2
lr_warmup_steps: 100
epochs: 3
max_seq_length: 512
learning_rate: 5e-5
```

**命令**：
```bash
litgpt finetune_full TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T \
  --data JSON \
  --data.json_path data/alpaca.json \
  --train.global_batch_size 8 \
  --train.micro_batch_size 2 \
  --train.lr_warmup_steps 100 \
  --train.epochs 3 \
  --train.learning_rate 5e-5
```

**显存**：~12GB VRAM
**时间**：A100 上约 4 小时

### Phi-2 全量微调

**配置**：
```yaml
global_batch_size: 8
micro_batch_size: 1
lr_warmup_steps: 100
epochs: 2
max_seq_length: 512
learning_rate: 3e-5
```

**命令**：
```bash
litgpt finetune_full microsoft/phi-2 \
  --data JSON \
  --data.json_path data/alpaca.json \
  --train.global_batch_size 8 \
  --train.micro_batch_size 1 \
  --train.epochs 2 \
  --train.learning_rate 3e-5
```

**显存**：~24GB VRAM

## 通用超参数模式

### 学习率

| 模型规模 | LoRA 学习率 | 全量微调学习率 |
|----------|-------------|----------------|
| <2B | 3e-4 | 5e-5 |
| 2-10B | 1e-4 | 3e-5 |
| 10-70B | 5e-5 | 1e-5 |

### LoRA 秩（r）

- **r=8**：默认值，平衡性好（推荐）
- **r=16**：更大容量，可训练参数翻倍
- **r=32**：最大容量，训练较慢
- **r=4**：最小配置，训练最快

**经验法则**：从 r=8 开始，如果欠拟合则增加。

### 批大小

| GPU 显存 | 微批次大小 | 全局批次大小 |
|----------|------------|--------------|
| 8GB | 1 | 8 |
| 16GB | 2 | 8-16 |
| 40GB | 4 | 16-32 |
| 80GB | 8 | 32-64 |

### 预热步数

- **小模型（<2B）**：10-50 步
- **中等模型（2-10B）**：100-200 步
- **大模型（>10B）**：200-500 步

### 训练轮数

- **指令微调**：1-3 轮
- **领域适配**：3-5 轮
- **小数据集（<10K）**：5-10 轮

## 高级配置

### 自定义学习率调度

```bash
litgpt finetune_lora meta-llama/Llama-2-7b-hf \
  --train.learning_rate 3e-4 \
  --train.lr_warmup_steps 100 \
  --train.min_lr 3e-6 \
  --train.lr_decay_iters 10000
```

### 梯度累积

```bash
# 在 16GB GPU 上模拟 global_batch_size=128
litgpt finetune_lora meta-llama/Llama-2-7b-hf \
  --train.global_batch_size 128 \
  --train.micro_batch_size 2
# 累积 64 步（128 / 2）
```

### 混合精度

```bash
litgpt finetune_lora meta-llama/Llama-2-7b-hf \
  --precision bf16-mixed  # BF16 混合精度
# 或
  --precision 16-mixed  # FP16 混合精度
```

### 更长上下文

```bash
litgpt finetune_lora meta-llama/Llama-3.1-8B \
  --train.max_seq_length 8192 \
  --train.micro_batch_size 1  # 为节省显存减小批次
```

## 显存优化

### 显存不足？尝试以下方法

1. **启用量化**：
   ```bash
   --quantize bnb.nf4  # 4 位 QLoRA
   ```

2. **减小批次大小**：
   ```bash
   --train.micro_batch_size 1
   ```

3. **降低 LoRA 秩**：
   ```bash
   --lora_r 4  # 代替 8
   ```

4. **使用 FSDP**（多 GPU）：
   ```bash
   litgpt finetune_lora meta-llama/Llama-2-7b-hf \
     --devices 4  # 使用 4 个 GPU 和 FSDP
   ```

5. **梯度检查点**：
   ```bash
   --train.gradient_accumulation_iters 16
   ```

## 数据格式

LitGPT 期望使用指令格式的 JSON 数据：

```json
[
  {
    "instruction": "法国的首都是什么？",
    "input": "",
    "output": "法国的首都是巴黎。"
  },
  {
    "instruction": "翻译成西班牙语：",
    "input": "你好世界",
    "output": "Hola mundo"
  }
]
```

**加载自定义数据**：
```bash
litgpt finetune_lora meta-llama/Llama-2-7b-hf \
  --data JSON \
  --data.json_path data/my_dataset.json \
  --data.val_split_fraction 0.1  # 10% 用于验证
```

## 合并与部署

微调完成后，合并 LoRA 权重：

```bash
litgpt merge_lora checkpoints/meta-llama/Llama-2-7b-hf/final_lora.pth
```

使用合并后的模型生成：

```bash
litgpt generate checkpoints/meta-llama/Llama-2-7b-hf-merged/ \
  --prompt "什么是机器学习？"
```

或通过 API 服务：

```bash
litgpt serve checkpoints/meta-llama/Llama-2-7b-hf-merged/
```

## 参考资料

- 配置中心：`config_hub/finetune/`
- 微调教程：`tutorials/finetune_*.md`
- 显存指南：`tutorials/oom.md`
