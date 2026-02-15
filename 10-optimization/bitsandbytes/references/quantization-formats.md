# 量化格式

bitsandbytes 中的 INT8、NF4、FP4 量化格式、双重量化和自定义配置完整指南。

## 概述

bitsandbytes 支持多种量化格式：
- **INT8**: 8 位整数量化（LLM.int8()）
- **NF4**: 4 位 NormalFloat（用于正态分布权重）
- **FP4**: 4 位 FloatPoint（用于均匀分布权重）
- **双重量化**: 对量化常数进行量化

## INT8 量化

### LLM.int8() 算法

LLM.int8() 使用混合 8 位/16 位矩阵乘法：
- 大多数特征（>99.9%）以 INT8 计算
- 异常特征（>阈值）以 FP16 计算
- 结果合并为最终输出

**内存**: 减少 50%（每参数 2 字节 → 1 字节）
**精度**: 下降 <0.5%

### 配置

```python
from transformers import BitsAndBytesConfig

config = BitsAndBytesConfig(
    load_in_8bit=True,
    llm_int8_threshold=6.0,  # 异常值阈值
    llm_int8_has_fp16_weight=False,  # 使用 INT8 存储
    llm_int8_skip_modules=["lm_head"]  # 跳过某些层
)
```

### 参数详解

**`llm_int8_threshold`**（默认：6.0）：
- 幅度 > 阈值的激活值保持在 FP16
- 更低 = 更多 FP16（更慢但更准确）
- 更高 = 更多 INT8（更快但不太准确）

```python
# 保守（更准确）
llm_int8_threshold=5.0

# 激进（更快）
llm_int8_threshold=8.0
```

**`llm_int8_has_fp16_weight`**（默认：False）：
- `False`: 以 INT8 存储权重（节省 50% 内存）
- `True`: 以 FP16 存储，仅在计算时量化（无内存节省）

**`llm_int8_skip_modules`**:
```python
# 跳过特定层（保持 FP16）
llm_int8_skip_modules=["lm_head", "embed_tokens"]
```

### 示例

```python
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-13b-hf",
    quantization_config=config,
    device_map="auto"
)

# 内存: 26GB (FP16) → 13GB (INT8)
```

### 何时使用 INT8

✅ **使用 INT8 的情况**：
- 需要高精度（损失 <0.5%）
- 模型用 50% 减少即可适配
- 有 Turing+ GPU（张量核心）

❌ **不使用的情况**：
- 需要最大内存节省（使用 4 位）
- 推理速度关键（使用 GPTQ/AWQ）

## 4 位量化

### NormalFloat4 (NF4)

为正态分布权重优化（大多数神经网络）。

**工作原理**：
- 选择用于最小化正态分布量化误差的区间
- 非对称量化区间
- 更适合 Transformer 权重

**配置**：
```python
config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4"  # NormalFloat4
)
```

**内存**: 减少 75%（每参数 2 字节 → 0.5 字节）

### FloatPoint4 (FP4)

用于均匀分布的标准 4 位浮点。

**工作原理**：
- 对称量化区间
- 更适合具有更广动态范围的权重
- 对 Transformer 较不常见

**配置**：
```python
config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="fp4"  # FloatPoint4
)
```

### NF4 vs FP4 对比

| 方面 | NF4 | FP4 |
|--------|-----|-----|
| 分布 | 正态 | 均匀 |
| 典型用途 | **Transformer** | CNN、不常见架构 |
| 精度 | **对大语言模型更好** | 对大语言模型较差 |
| 速度 | 相同 | 相同 |
| 推荐 | ✅ 默认 | 仅在 NF4 失败时使用 |

**经验法则**: Transformer 始终使用 NF4。

### 示例对比

```python
# NF4（推荐）
nf4_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4"
)

# FP4（替代）
fp4_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="fp4"
)

# 加载并比较
model_nf4 = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    quantization_config=nf4_config
)

model_fp4 = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    quantization_config=fp4_config
)

# MMLU 上的典型结果：
# NF4: 45.2%
# FP4: 43.8%
# FP16: 45.9%
```

## 计算数据类型

`bnb_4bit_compute_dtype` 控制实际计算使用的精度。

### 选项

**torch.bfloat16**（推荐）：
```python
bnb_4bit_compute_dtype=torch.bfloat16
```
- 速度和精度的良好平衡
- A100/H100 推荐
- 防止数值不稳定

**torch.float16**:
```python
bnb_4bit_compute_dtype=torch.float16
```
- 比 BF16 稍快
- 有溢出/下溢风险
- 仅在 BF16 不可用时使用

**torch.float32**:
```python
bnb_4bit_compute_dtype=torch.float32
```
- 最准确
- 最慢（无张量核心加速）
- 仅用于调试

### 性能对比

| 数据类型 | 速度 | 精度 | 内存 |
|-------|-------|----------|--------|
| FP32 | 1×（基准） | 100% | 4 字节 |
| FP16 | 3-4× | 99.5% | 2 字节 |
| BF16 | 3-4× | **99.8%** | 2 字节 |

**推荐**: 如果支持，始终使用 `torch.bfloat16`。

## 双重量化

对量化常数进行量化以获得额外内存节省。

### 工作原理

标准 4 位量化存储：
- 4 位量化权重
- FP32 缩放因子（每块 4 字节）

双重量化：
- 4 位量化权重
- **INT8 量化缩放因子**（每块 1 字节）

**额外节省**: 约 2-3% 内存减少

### 配置

```python
config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True  # 启用双重量化
)
```

### 示例

```python
# 无双重量化
model_single = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-70b-hf",
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=False
    )
)
# 内存: ~36GB

# 有双重量化
model_double = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-70b-hf",
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True
    )
)
# 内存: ~35GB（节省 ~1GB）
```

**精度影响**: 可忽略（<0.1%）

**推荐**: 始终启用以获得最大内存节省。

## 量化存储

控制量化权重的存储数据类型（对 FSDP 重要）。

### 配置

```python
config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_storage=torch.bfloat16  # 存储数据类型
)
```

### 何时使用

**默认（uint8）**：
- 单 GPU 训练/推理
- 无特殊要求

**torch.bfloat16**（用于 FSDP）：
```python
bnb_4bit_quant_storage=torch.bfloat16
```
- **FSDP+QLoRA 必需**
- 确保 4 位层与常规层包装方式相同
- 启用正确的模型分片

### 示例：FSDP 配置

```python
# 关键：为 FSDP 设置 quant_storage
fsdp_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_storage=torch.bfloat16  # 必须匹配 torch_dtype！
)

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-70b-hf",
    quantization_config=fsdp_config,
    torch_dtype=torch.bfloat16  # 必须匹配 quant_storage！
)
```

## 推荐配置

### 生产推理（最佳精度）

```python
BitsAndBytesConfig(
    load_in_8bit=True,
    llm_int8_threshold=6.0
)
```

**用例**: 最大精度，节省 50% 内存

### 生产推理（最大内存节省）

```python
BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True
)
```

**用例**: 节省 75% 内存，精度损失 <1%

### QLoRA 训练（单 GPU）

```python
BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True
)
```

**用例**: 在 RTX 3090 上微调 70B 模型

### FSDP + QLoRA（多 GPU）

```python
BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_storage=torch.bfloat16  # 关键！
)
```

**用例**: 在 8×H100 上微调 405B 模型

## 高级：分块量化

bitsandbytes 使用分块量化：
- 权重分为块（通常 64 或 128 个元素）
- 每个块有自己的缩放因子
- 比张量级量化精度更高

**块大小**（自动确定）：
```python
# 典型块大小
# 4 位：每块 64 个元素
# 8 位：每块 64 个元素
```

**无法配置**（内部实现细节）。

## 量化质量指标

### 困惑度（越低越好）

| 模型 | FP16 | INT8 | NF4 | NF4+DQ |
|-------|------|------|-----|--------|
| Llama 2 7B | 5.12 | 5.14 | 5.18 | 5.19 |
| Llama 2 13B | 4.88 | 4.90 | 4.93 | 4.94 |
| Llama 2 70B | 3.32 | 3.33 | 3.35 | 3.36 |

**结论**: 所有量化方法下降 <1%

### MMLU 精度（越高越好）

| 模型 | FP16 | INT8 | NF4 | FP4 |
|-------|------|------|-----|-----|
| Llama 2 7B | 45.9% | 45.7% | 45.2% | 43.8% |
| Llama 2 13B | 54.8% | 54.6% | 54.1% | 52.9% |
| Llama 2 70B | 68.9% | 68.7% | 68.4% | 67.2% |

**结论**: NF4 对 Transformer 明显优于 FP4

## 故障排除

### "量化失败" 错误

尝试不同的量化类型：
```python
# 如果 NF4 失败
bnb_4bit_quant_type="fp4"
```

### 数值不稳定

使用 BF16 计算：
```python
bnb_4bit_compute_dtype=torch.bfloat16
```

### 4 位质量差

1. 尝试 8 位：
   ```python
   load_in_8bit=True
   ```

2. 启用双重量化：
   ```python
   bnb_4bit_use_double_quant=True
   ```

3. 使用 BF16 计算数据类型

### FSDP 错误

确保 quant_storage 匹配 torch_dtype：
```python
bnb_4bit_quant_storage=torch.bfloat16
torch_dtype=torch.bfloat16  # 必须匹配！
```

## 参考资料

- LLM.int8() 论文: "LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale" (2022)
- QLoRA 论文: "QLoRA: Efficient Finetuning of Quantized LLMs" (2023)
- bitsandbytes GitHub: https://github.com/bitsandbytes-foundation/bitsandbytes
- HuggingFace 量化文档: https://huggingface.co/docs/transformers/quantization/bitsandbytes
