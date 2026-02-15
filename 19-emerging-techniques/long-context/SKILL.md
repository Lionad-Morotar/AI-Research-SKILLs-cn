---
name: long-context
description: 使用 RoPE、YaRN、ALiBi 和位置插值技术扩展 transformer 模型的上下文窗口。适用于处理长文档（32k-128k+ tokens）、将预训练模型扩展到原始上下文限制之外，或实现高效的位置编码。涵盖旋转嵌入、注意力偏置、插值方法和外推策略，面向大语言模型。
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [Emerging Techniques, Long Context, RoPE, YaRN, ALiBi, Position Interpolation, Extended Context, Rotary Embeddings, Attention Bias, Context Extension, Positional Encoding]
dependencies: [transformers, torch, flash-attn]
---

# 长上下文：扩展 Transformer 上下文窗口

## 何时使用此 Skill

在以下情况下使用长上下文技术：
- **处理长文档**（32k、64k、128k+ tokens）时使用 transformer 模型
- **扩展上下文窗口**，针对预训练模型（LLaMA、Mistral 等）
- **实现高效的位置编码**（RoPE、ALiBi）
- **训练具有长度外推能力的模型**
- **部署高效处理可变长度输入的模型**
- **微调现有模型**以实现更长上下文，且计算开销最小

**核心技术**：RoPE（旋转位置嵌入）、YaRN、ALiBi（带线性偏置的注意力）、位置插值

**相关论文**：RoFormer (arXiv 2104.09864)、YaRN (arXiv 2309.00071)、ALiBi (arXiv 2108.12409)、位置插值 (arXiv 2306.15595)

## 安装

```bash
# HuggingFace Transformers（包含 RoPE、YaRN 支持）
pip install transformers torch

# 用于自定义实现
pip install einops  # 张量操作
pip install rotary-embedding-torch  # 独立的 RoPE

# 可选：FlashAttention 以提高效率
pip install flash-attn --no-build-isolation
```

## 快速开始

### RoPE（旋转位置嵌入）

```python
import torch
import torch.nn as nn

class RotaryEmbedding(nn.Module):
    """旋转位置嵌入 (RoPE)。"""

    def __init__(self, dim, max_seq_len=8192, base=10000):
        super().__init__()
        # 计算逆频率
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        self.max_seq_len = max_seq_len

    def forward(self, seq_len, device):
        # 位置索引
        t = torch.arange(seq_len, device=device).type_as(self.inv_freq)

        # 计算频率
        freqs = torch.outer(t, self.inv_freq)  # (seq_len, dim/2)

        # 计算 sin 和 cos
        emb = torch.cat((freqs, freqs), dim=-1)  # (seq_len, dim)
        return emb.cos(), emb.sin()

def rotate_half(x):
    """旋转一半的隐藏维度。"""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(q, k, cos, sin):
    """将旋转嵌入应用于查询和键。"""
    # q, k 形状: (batch, heads, seq_len, dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed

# 使用示例
rope = RotaryEmbedding(dim=64, max_seq_len=8192)
cos, sin = rope(seq_len=2048, device='cuda')

# 在注意力层中
q_rotated, k_rotated = apply_rotary_pos_emb(query, key, cos, sin)
```

### ALiBi（带线性偏置的注意力）

```python
def get_alibi_slopes(num_heads):
    """获取每个注意力头的 ALiBi 斜率值。"""
    def get_slopes_power_of_2(n):
        start = 2 ** (-(2 ** -(math.log2(n) - 3)))
        ratio = start
        return [start * (ratio ** i) for i in range(n)]

    if math.log2(num_heads).is_integer():
        return get_slopes_power_of_2(num_heads)
    else:
        # 最接近的 2 的幂
        closest_power = 2 ** math.floor(math.log2(num_heads))
        slopes = get_slopes_power_of_2(closest_power)
        # 添加额外的斜率
        extra = get_slopes_power_of_2(2 * closest_power)
        slopes.extend(extra[0::2][:num_heads - closest_power])
        return slopes

def create_alibi_bias(seq_len, num_heads):
    """创建 ALiBi 注意力偏置。"""
    # 距离矩阵
    context_position = torch.arange(seq_len)
    memory_position = torch.arange(seq_len)
    relative_position = memory_position[None, :] - context_position[:, None]

    # 获取斜率
    slopes = torch.tensor(get_alibi_slopes(num_heads))

    # 将斜率应用于距离
    alibi = slopes[:, None, None] * relative_position[None, :, :]
    return alibi  # (num_heads, seq_len, seq_len)

# 在注意力中使用
num_heads = 8
seq_len = 2048
alibi_bias = create_alibi_bias(seq_len, num_heads).to('cuda')

# 将偏置添加到注意力分数
# attn_scores 形状: (batch, num_heads, seq_len, seq_len)
attn_scores = attn_scores + alibi_bias
attn_weights = torch.softmax(attn_scores, dim=-1)
```

### LLaMA 的位置插值

```python
from transformers import LlamaForCausalLM, LlamaTokenizer

# 原始上下文：2048 tokens
model = LlamaForCausalLM.from_pretrained("meta-llama/Llama-2-7b-hf")

# 使用位置插值扩展到 32k
# 修改 RoPE 基础频率
model.config.rope_scaling = {
    "type": "linear",
    "factor": 16.0  # 2048 * 16 = 32768
}

# 或使用动态缩放
model.config.rope_scaling = {
    "type": "dynamic",
    "factor": 16.0
}

# 使用长文档微调（需要的步数很少）
# 此配置更改后，位置插值即可开箱即用
```

## 核心概念

### 1. RoPE（旋转位置嵌入）

**工作原理：**
- 通过旋转矩阵编码绝对位置
- 在注意力中提供相对位置依赖性
- 支持长度外推

**数学公式：**
```
q_m = (W_q * x_m) * e^(imθ)
k_n = (W_k * x_n) * e^(inθ)

其中 θ_j = base^(-2j/d), j ∈ [0, d/2)
```

**优势：**
- token 间的依赖性随距离衰减
- 与线性注意力兼容
- 比绝对位置编码具有更好的外推能力

### 2. YaRN（Yet another RoPE extensioN）

**核心创新：**
- NTK 感知插值（神经正切核）
- 注意力温度缩放
- 高效的上下文扩展（比基线少用 10 倍 tokens）

**参数：**
```python
# YaRN 配置
yarn_config = {
    "scale": 16,                    # 扩展因子
    "original_max_position": 2048,  # 基础上下文
    "extrapolation_factor": 1.0,    # NTK 参数
    "attn_factor": 1.0,             # 注意力缩放
    "beta_fast": 32,                # 高频缩放
    "beta_slow": 1,                 # 低频缩放
}
```

**性能：**
- 将 LLaMA 扩展到 128k tokens
- 比基线少 2.5 倍训练步数
- 最先进的上下文窗口扩展

### 3. ALiBi（带线性偏置的注意力）

**核心理念：**
- 不向 token 添加位置嵌入
- 直接对注意力分数应用距离惩罚
- 偏置与键-查询距离成正比

**公式：**
```
attention_bias[i, j] = -m * |i - j|

其中 m = 每个注意力头的斜率
```

**优势：**
- 比正弦嵌入训练快 11%
- 内存使用减少 11%
- 强大的长度外推能力（训练 1k，测试 2k+）
- 对近期性的归纳偏置

### 4. 位置插值

**技术：**
- 线性缩小位置索引
- 在训练范围内插值（而非外推到范围之外）
- 需要最少的微调

**公式：**
```
# 原始：位置索引 [0, 1, 2, ..., L]
# 扩展后：位置索引 [0, 0.5, 1.0, ..., L/2]
# （对于 2 倍扩展）

scaled_position[i] = i / extension_factor
```

**结果：**
- LLaMA 7B-65B 扩展到 32k tokens
- 1000 步微调即足够
- 比外推稳定性高 600 倍

## 方法比较

| 方法 | 最大上下文 | 所需训练 | 内存 | 外推能力 | 最佳用途 |
|--------|-------------|-----------------|--------|---------------|----------|
| **RoPE** | 8k-32k | 完整预训练 | 中等 | 良好 | 新模型 |
| **YaRN** | 32k-128k | 最少（10 倍效率） | 中等 | 优秀 | 扩展现有模型 |
| **ALiBi** | 无限制 | 完整预训练 | 低（-11%） | 优秀 | 从头训练 |
| **位置插值** | 32k+ | 最少（1k 步） | 中等 | 差（设计如此） | 快速扩展 |

## 实现模式

### HuggingFace Transformers 集成

```python
from transformers import AutoModelForCausalLM, AutoConfig

# RoPE 与 YaRN 缩放
config = AutoConfig.from_pretrained("mistralai/Mistral-7B-v0.1")
config.rope_scaling = {
    "type": "yarn",
    "factor": 8.0,
    "original_max_position_embeddings": 8192,
    "attention_factor": 1.0
}

model = AutoModelForCausalLM.from_config(config)

# 位置插值（更简单）
config.rope_scaling = {
    "type": "linear",
    "factor": 4.0
}

# 动态缩放（根据输入长度调整）
config.rope_scaling = {
    "type": "dynamic",
    "factor": 8.0
}
```

### 自定义 RoPE 实现

```python
class LongContextAttention(nn.Module):
    """带 RoPE 的多头注意力。"""

    def __init__(self, hidden_size, num_heads, max_seq_len=32768):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        # Q, K, V 投影
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.o_proj = nn.Linear(hidden_size, hidden_size)

        # RoPE
        self.rotary_emb = RotaryEmbedding(
            dim=self.head_dim,
            max_seq_len=max_seq_len
        )

    def forward(self, hidden_states):
        batch_size, seq_len, _ = hidden_states.shape

        # 投影到 Q, K, V
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        # 为多头重塑
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # 应用 RoPE
        cos, sin = self.rotary_emb(seq_len, device=hidden_states.device)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # 标准注意力
        attn_output = F.scaled_dot_product_attention(q, k, v)

        # 重塑并投影
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, -1)
        output = self.o_proj(attn_output)

        return output
```

## 长上下文微调

### 最小化微调（位置插值）

```python
from transformers import Trainer, TrainingArguments

# 扩展模型配置
model.config.max_position_embeddings = 32768
model.config.rope_scaling = {"type": "linear", "factor": 16.0}

# 训练参数（需要的步数很少）
training_args = TrainingArguments(
    output_dir="./llama-32k",
    num_train_epochs=1,
    max_steps=1000,           # 只需 1000 步！
    per_device_train_batch_size=1,
    gradient_accumulation_steps=16,
    learning_rate=2e-5,
    warmup_steps=100,
    logging_steps=10,
    save_steps=500,
)

# 在长文档上训练
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=long_document_dataset,  # 32k token 序列
)

trainer.train()
```

### YaRN 微调

```bash
# 克隆 YaRN 实现
git clone https://github.com/jquesnelle/yarn
cd yarn

# 使用 YaRN 微调 LLaMA
python scripts/train.py \
    --model meta-llama/Llama-2-7b-hf \
    --scale 16 \
    --rope_theta 10000 \
    --max_length 32768 \
    --batch_size 1 \
    --gradient_accumulation 16 \
    --steps 400 \
    --learning_rate 2e-5
```

## 最佳实践

### 1. 选择正确的方法

```python
# 对于新模型（从头训练）
use_method = "ALiBi"  # 最佳外推能力，最低内存

# 对于扩展现有的 RoPE 模型
use_method = "YaRN"  # 最高效的扩展（少 10 倍数据）

# 对于最小计算开销的快速扩展
use_method = "Position Interpolation"  # 1000 步

# 对于中等扩展和良好效率
use_method = "Linear RoPE Scaling"  # 内置，简单
```

### 2. 缩放因子选择

```python
# 保守（更安全，质量更好）
scaling_factor = 2.0  # 8k → 16k

# 适度（良好平衡）
scaling_factor = 4.0  # 8k → 32k

# 激进（需要更多微调）
scaling_factor = 8.0  # 8k → 64k
scaling_factor = 16.0  # 8k → 128k

# 规则：更大的因子需要更多微调步数
steps_needed = 100 * scaling_factor  # 粗略估计
```

### 3. 微调数据

```python
# ✅ 好：匹配目标长度的长文档
train_data = [
    {"text": long_doc_32k_tokens},  # 完整 32k
    {"text": long_doc_24k_tokens},  # 不同长度
    {"text": long_doc_16k_tokens},
]

# ❌ 差：短文档（无法学习长上下文）
train_data = [
    {"text": short_doc_2k_tokens},
]

# 使用如下数据集：
# - PG-19（书籍，长文本）
# - arXiv 论文
# - 长对话
# - GitHub 仓库（连接的文件）
```

### 4. 避免常见陷阱

```python
# ❌ 差：不微调就应用位置插值
model.config.rope_scaling = {"type": "linear", "factor": 16.0}
# 模型在不微调的情况下表现会很差！

# ✅ 好：缩放后微调
model.config.rope_scaling = {"type": "linear", "factor": 16.0}
fine_tune(model, long_documents, steps=1000)

# ❌ 差：没有数据就进行过于激进的缩放
scale_to_1M_tokens()  # 没有大量微调将无法工作

# ✅ 好：增量缩放
# 8k → 16k → 32k → 64k（每步微调）
```

## 生产部署

### 长上下文推理

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

# 加载长上下文模型
model = AutoModelForCausalLM.from_pretrained(
    "togethercomputer/LLaMA-2-7B-32K",  # 32k 上下文
    torch_dtype=torch.float16,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained("togethercomputer/LLaMA-2-7B-32K")

# 处理长文档
long_text = "..." * 30000  # 30k tokens
inputs = tokenizer(long_text, return_tensors="pt", truncation=False).to('cuda')

# 生成
outputs = model.generate(
    **inputs,
    max_new_tokens=512,
    temperature=0.7,
)

response = tokenizer.decode(outputs[0], skip_special_tokens=True)
```

### 内存优化

```python
# 使用梯度检查点进行微调
model.gradient_checkpointing_enable()

# 使用 Flash Attention 2
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    attn_implementation="flash_attention_2",  # 2-3 倍加速
    torch_dtype=torch.float16
)

# 使用分页注意力 (vLLM)
from vllm import LLM

llm = LLM(
    model="togethercomputer/LLaMA-2-7B-32K",
    max_model_len=32768,  # 32k 上下文
    gpu_memory_utilization=0.9
)
```

## 资源

- **RoPE 论文**: https://arxiv.org/abs/2104.09864 (RoFormer)
- **YaRN 论文**: https://arxiv.org/abs/2309.00071
- **ALiBi 论文**: https://arxiv.org/abs/2108.12409 (Train Short, Test Long)
- **位置插值**: https://arxiv.org/abs/2306.15595
- **HuggingFace RoPE 工具**: https://github.com/huggingface/transformers/blob/main/src/transformers/modeling_rope_utils.py
- **YaRN 实现**: https://github.com/jquesnelle/yarn
- **Together AI 博客**: https://www.together.ai/blog/llama-2-7b-32k

## 另见

- `references/rope.md` - 详细的 RoPE 实现和理论
- `references/extension_methods.md` - YaRN、ALiBi、位置插值比较
- `references/fine_tuning.md` - 完整的上下文扩展微调指南


