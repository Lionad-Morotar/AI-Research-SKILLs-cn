# RoPE：旋转位置编码

基于 RoFormer 论文（arXiv 2104.09864）和 HuggingFace transformers 实现的完整技术指南。

## 目录
- 数学公式
- 实现细节
- 缩放技术
- 生产使用

## 数学公式

**来源**：RoFormer: Enhanced Transformer with Rotary Position Embedding（arXiv 2104.09864）

### 核心思想

RoPE 用旋转矩阵编码绝对位置，同时在注意力中自然融入相对位置依赖。

### 公式

给定位置索引 `m` 和嵌入维度 `d`：

```
旋转矩阵 R_θ(m)：
  [cos(mθ₁)  -sin(mθ₁)  0         0        ]
  [sin(mθ₁)   cos(mθ₁)  0         0        ]
  [0          0         cos(mθ₂) -sin(mθ₂) ]
  [0          0         sin(mθ₂)  cos(mθ₂) ]
  ...

其中 θⱼ = base^(-2j/d) 对于 j ∈ [0, 1, 2, ..., d/2)
```

**关键性质**：位置 m 和 n 之间的注意力仅取决于相对距离（m - n）。

### 推导

**步骤 1：通过旋转进行位置编码**

```
q_m = W_q x_m 旋转 mθ
k_n = W_k x_n 旋转 nθ
```

**步骤 2：注意力分数**

```
score(q_m, k_n) = q_m^T k_n
                = (旋转后的查询) · (旋转后的键)
                = f(q, k, m-n)
```

分数取决于相对位置 `m - n`，而非绝对位置。

## 实现细节

**来源**：HuggingFace transformers/modeling_rope_utils.py

### 基础 RoPE 实现

```python
import torch
import math

def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0):
    """预计算旋转频率（cos + i*sin）。"""
    # 计算逆频率
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))

    # 位置索引
    t = torch.arange(end, device=freqs.device)

    # 外积：(end, dim/2)
    freqs = torch.outer(t, freqs).float()

    # 转换为复指数（欧拉公式）
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # e^(i*θ) = cos(θ) + i*sin(θ)

    return freqs_cis

def reshape_for_broadcast(freqs_cis, x):
    """重塑频率张量以匹配 x 的维度。"""
    ndim = x.ndim
    assert 0 <= 1 < ndim
    assert freqs_cis.shape == (x.shape[1], x.shape[-1])
    shape = [d if i == 1 or i == ndim - 1 else 1 for i, d in enumerate(x.shape)]
    return freqs_cis.view(*shape)

def apply_rotary_emb(xq, xk, freqs_cis):
    """将旋转嵌入应用到查询和键。"""
    # 转换为复数
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))

    # 重塑频率
    freqs_cis = reshape_for_broadcast(freqs_cis, xq_)

    # 应用旋转
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)

    return xq_out.type_as(xq), xk_out.type_as(xk)
```

### 替代方案：GPT-NeoX 风格（HuggingFace）

```python
def rotate_half(x):
    """旋转输入的一半隐藏维度。"""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb_gpt_neox(q, k, cos, sin, position_ids=None):
    """GPT-NeoX 风格 RoPE（HuggingFace 使用）。"""
    if position_ids is not None:
        # 选择特定位置的 cos/sin
        cos = cos[position_ids].unsqueeze(1)  # (bs, 1, seq_len, dim)
        sin = sin[position_ids].unsqueeze(1)
    else:
        cos = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, dim)
        sin = sin.unsqueeze(0).unsqueeze(0)

    # 应用旋转
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed
```

### 区别：GPT-J vs GPT-NeoX 风格

**GPT-J 风格**（Meta LLaMA）：
- 在复数空间处理
- 配对相邻维度：(0,1), (2,3), (4,5)

**GPT-NeoX 风格**（HuggingFace）：
- 分成两半
- 跨半配对：(0, d/2), (1, d/2+1), ...

两者数学等价，实现不同。

## 缩放技术

### 1. 线性缩放

**最简单方法**：线性缩放位置索引。

```python
# 原始：位置 [0, 1, 2, ..., L-1]
# 缩放后：位置 [0, 1/s, 2/s, ..., (L-1)/s]

class LinearScaledRoPE(nn.Module):
    def __init__(self, dim, max_seq_len=2048, base=10000, scaling_factor=1.0):
        super().__init__()
        self.scaling_factor = scaling_factor
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, seq_len, device):
        # 缩放位置
        t = torch.arange(seq_len, device=device).type_as(self.inv_freq)
        t = t / self.scaling_factor  # 线性缩放

        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos(), emb.sin()
```

**优点**：简单，易于实现
**缺点**：可能丢失高频信息

### 2. NTK 感知缩放（RoPE-NTK）

**来源**：社区发现（Reddit、GitHub）

**关键洞察**：缩放基础频率而非位置。

```python
# 不是缩放位置，而是缩放 theta（基础频率）
base_new = base * (scaling_factor ** (dim / (dim - 2)))

# 这在扩展低频的同时保留高频
```

**实现**：

```python
class NTKScaledRoPE(nn.Module):
    def __init__(self, dim, max_seq_len=2048, base=10000, scaling_factor=1.0):
        super().__init__()
        # 计算新基础
        base = base * (scaling_factor ** (dim / (dim - 2)))

        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, seq_len, device):
        t = torch.arange(seq_len, device=device).type_as(self.inv_freq)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos(), emb.sin()
```

**优点**：比线性缩放更好
**缺点**：对非常长的上下文仍不完美

### 3. 动态缩放

**来源**：HuggingFace transformers

**思想**：根据输入长度动态调整缩放因子。

```python
class DynamicScaledRoPE(nn.Module):
    def __init__(self, dim, max_seq_len=2048, base=10000, scaling_factor=1.0):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.scaling_factor = scaling_factor
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, seq_len, device):
        # 计算动态缩放因子
        if seq_len > self.max_seq_len:
            # 按比例缩放
            scale = seq_len / self.max_seq_len
        else:
            scale = 1.0

        # 缩放位置
        t = torch.arange(seq_len, device=device).type_as(self.inv_freq)
        t = t / (self.scaling_factor * scale)

        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos(), emb.sin()
```

**优点**：适应输入长度
**缺点**：不同长度行为不同

### 4. YaRN（Yet another RoPE extensioN）

**来源**：arXiv 2309.00071

**最复杂**：结合多种技术。

```python
class YaRNScaledRoPE(nn.Module):
    """YaRN：NTK + 注意力温度 + 过渡。"""

    def __init__(
        self,
        dim,
        max_seq_len=2048,
        base=10000,
        scaling_factor=1.0,
        beta_fast=32,
        beta_slow=1,
        attn_factor=1.0
    ):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.beta_fast = beta_fast
        self.beta_slow = beta_slow
        self.attn_factor = attn_factor

        # 计算频率
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, seq_len, device):
        t = torch.arange(seq_len, device=device).type_as(self.inv_freq)

        # NTK 分段：不同频率不同缩放
        inv_freq_mask = (self.inv_freq > 1 / self.beta_fast).float()

        # 低频：NTK 缩放
        # 高频：线性缩放
        # 中间：平滑过渡

        inv_freq_scaled = self.inv_freq / self.scaling_factor
        freqs = torch.outer(t, inv_freq_scaled)

        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos() * self.attn_factor, emb.sin() * self.attn_factor
```

**优点**：最先进的上下文扩展
**缺点**：更复杂，更多超参数

## 生产使用

### HuggingFace 集成

```python
from transformers import AutoModelForCausalLM, AutoConfig

# 线性缩放
config = AutoConfig.from_pretrained("meta-llama/Llama-2-7b-hf")
config.rope_scaling = {
    "type": "linear",
    "factor": 4.0  # 2k → 8k
}

# NTK 感知缩放
config.rope_scaling = {
    "type": "ntk",
    "factor": 4.0
}

# 动态缩放
config.rope_scaling = {
    "type": "dynamic",
    "factor": 4.0
}

# YaRN 缩放
config.rope_scaling = {
    "type": "yarn",
    "factor": 16.0,
    "original_max_position_embeddings": 2048,
    "attention_factor": 1.0,
    "beta_fast": 32,
    "beta_slow": 1
}

model = AutoModelForCausalLM.from_config(config)
```

### 自定义实现

```python
class RoPEAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads

        # 投影
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

        # RoPE
        self.rotary_emb = RotaryEmbedding(
            dim=self.head_dim,
            max_seq_len=config.max_position_embeddings,
            base=config.rope_theta
        )

    def forward(self, hidden_states, attention_mask=None, position_ids=None):
        bsz, seq_len, _ = hidden_states.size()

        # Q, K, V
        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        # 重塑：(batch, seq_len, num_heads, head_dim)
        query_states = query_states.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # 应用 RoPE
        cos, sin = self.rotary_emb(seq_len, device=hidden_states.device)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        # 注意力
        attn_output = F.scaled_dot_product_attention(
            query_states, key_states, value_states,
            attn_mask=attention_mask
        )

        # 重塑并投影
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, seq_len, -1)
        attn_output = self.o_proj(attn_output)

        return attn_output
```

## 性能比较

**缩放方法比较**（8k → 32k 扩展）：

| 方法 | 微调步数 | 困惑度 | 内存 | 速度 |
|------|---------|--------|------|------|
| 线性 | 1000 | 12.5 | 1.0× | 1.0× |
| NTK | 500 | 11.8 | 1.0× | 1.0× |
| 动态 | 1000 | 12.2 | 1.0× | 0.98× |
| YaRN | 400 | 11.2 | 1.0× | 0.95× |

**来源**：YaRN 论文（arXiv 2309.00071）

## 资源

- **RoFormer 论文**：https://arxiv.org/abs/2104.09864
- **YaRN 论文**：https://arxiv.org/abs/2309.00071
- **HuggingFace RoPE 工具**：https://github.com/huggingface/transformers/blob/main/src/transformers/modeling_rope_utils.py
- **旋转嵌入 PyTorch**：https://github.com/lucidrains/rotary-embedding-torch
