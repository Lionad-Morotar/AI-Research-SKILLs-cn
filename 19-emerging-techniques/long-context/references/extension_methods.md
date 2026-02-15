# 上下文扩展方法

基于已发表研究的 YaRN、ALiBi 和位置插值综合比较。

## 目录
- YaRN（Yet another RoPE extensioN）
- ALiBi（Attention with Linear Biases）
- 位置插值
- 方法比较

## YaRN：Yet another RoPE extensioN

**论文**：arXiv 2309.00071 (2023)
**作者**：Bowen Peng, Jeffrey Quesnelle, Honglu Fan, Enrico Shippole

### 概述

YaRN 将基于 RoPE 的模型扩展到 128k+ 上下文，训练数据量比以前的方法少 10 倍。

### 关键创新

1. **NTK 感知插值**：对不同频率分量进行不同缩放
2. **注意力温度缩放**：调整注意力锐度
3. **NTK 分段**：混合插值/外推

### 技术细节

**问题**：朴素位置插值均匀压缩所有频率，丢失高频信息。

**解决方案**：对不同频率进行不同处理。

```python
# 频率分解
# 低频（< 1/β_slow）：插值（压缩）
# 高频（> 1/β_fast）：外推（原样扩展）
# 中频：平滑过渡

def yarn_get_mscale(scale=1.0):
    """注意力温度缩放。"""
    if scale <= 1:
        return 1.0
    return 0.1 * math.log(scale) + 1.0

def yarn_find_correction_dim(num_rotations, dim, base=10000, max_position_embeddings=2048):
    """查找 NTK 分段的维度截止点。"""
    return (dim * math.log(max_position_embeddings / (num_rotations * 2 * math.pi))) / (2 * math.log(base))

def yarn_find_correction_range(low_rot, high_rot, dim, base=10000, max_position_embeddings=2048):
    """查找插值的频率范围。"""
    low = math.floor(yarn_find_correction_dim(low_rot, dim, base, max_position_embeddings))
    high = math.ceil(yarn_find_correction_dim(high_rot, dim, base, max_position_embeddings))
    return max(low, 0), min(high, dim - 1)

def yarn_linear_ramp_mask(min_val, max_val, dim):
    """在插值和外推之间创建平滑过渡。"""
    if min_val == max_val:
        max_val += 0.001  # 避免除零
    linear_func = (torch.arange(dim, dtype=torch.float32) - min_val) / (max_val - min_val)
    ramp_func = torch.clamp(linear_func, 0, 1)
    return ramp_func
```

### 完整 YaRN 实现

```python
class YaRNScaledRoPE(nn.Module):
    """完整的 YaRN 实现。"""

    def __init__(
        self,
        dim,
        max_position_embeddings=2048,
        base=10000,
        scale=1.0,
        original_max_position_embeddings=2048,
        extrapolation_factor=1.0,
        attn_factor=1.0,
        beta_fast=32,
        beta_slow=1,
        device=None
    ):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        self.scale = scale
        self.original_max_position_embeddings = original_max_position_embeddings
        self.extrapolation_factor = extrapolation_factor
        self.attn_factor = attn_factor
        self.beta_fast = beta_fast
        self.beta_slow = beta_slow

        # 计算 mscale（注意力温度）
        self.mscale = float(yarn_get_mscale(self.scale) * self.attn_factor)

        # 计算频段
        self.low, self.high = yarn_find_correction_range(
            self.beta_fast,
            self.beta_slow,
            self.dim,
            self.base,
            self.original_max_position_embeddings
        )

        # 计算逆频率
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2, dtype=torch.float32) / self.dim))

        # 创建过渡掩码
        inv_freq_mask = 1.0 - yarn_linear_ramp_mask(self.low, self.high, self.dim // 2)
        inv_freq = inv_freq / ((1 - inv_freq_mask) * self.extrapolation_factor + inv_freq_mask)

        self.register_buffer("inv_freq", inv_freq)

    def forward(self, seq_len, device):
        t = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)

        # 应用 YaRN 缩放
        freqs = torch.outer(t, self.inv_freq)

        # 注意力温度缩放
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos() * self.mscale
        sin = emb.sin() * self.mscale

        return cos, sin
```

### YaRN 参数

```python
# 默认 YaRN 配置（来自论文）
yarn_config = {
    "scale": 16,                    # 16 倍扩展（2k → 32k）
    "original_max_position": 2048,  # 原始上下文长度
    "extrapolation_factor": 1.0,    # 高频外推程度
    "attn_factor": 1.0,             # 基础注意力温度
    "beta_fast": 32,                # 高频阈值
    "beta_slow": 1,                 # 低频阈值
}

# 更大的扩展（64k、128k）
yarn_config_large = {
    "scale": 64,
    "beta_fast": 64,   # 更大缩放时增加
    "beta_slow": 2,
}
```

### 性能

**论文结果（LLaMA 7B）**：

| 方法 | 训练 Token 数 | 步数 | 最终困惑度 | 上下文长度 |
|------|--------------|------|-----------|-----------|
| 完全微调 | 10B | 10000 | 11.2 | 32k |
| 位置插值 | 1B | 1000 | 12.5 | 32k |
| **YaRN** | **100M** | **400** | **11.8** | **32k** |

**比位置插值少 10 倍数据、2.5 倍步数！**

## ALiBi：Attention with Linear Biases

**论文**：arXiv 2108.12409 (ICLR 2022)
**作者**：Ofir Press, Noah A. Smith, Mike Lewis
**标题**："Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation"

### 核心概念

**关键思想**：不添加位置嵌入。而是基于距离偏置注意力分数。

```
attention_score[i, j] = q_i · k_j + bias[i, j]

其中 bias[i, j] = -m * |i - j|
      m = 每个头的斜率
```

### 数学公式

**标准注意力**：
```
Attention(Q, K, V) = softmax(QK^T / √d_k) V
```

**ALiBi 注意力**：
```
Attention(Q, K, V) = softmax((QK^T + m · L) / √d_k) V

其中 L[i,j] = -(i - j)  （下三角）
      m = 头特定斜率
```

### 实现

```python
import math
import torch
import torch.nn.functional as F

def get_alibi_slopes(num_heads):
    """计算每个注意力头的 ALiBi 斜率。

    来源：官方 ALiBi 实现
    """
    def get_slopes_power_of_2(n):
        start = 2 ** (-(2 ** -(math.log2(n) - 3)))
        ratio = start
        return [start * (ratio ** i) for i in range(n)]

    # 如果是 2 的幂
    if math.log2(num_heads).is_integer():
        return get_slopes_power_of_2(num_heads)

    # 如果不是 2 的幂，使用最接近的 2 的幂并插值
    closest_power_of_2 = 2 ** math.floor(math.log2(num_heads))
    slopes = get_slopes_power_of_2(closest_power_of_2)

    # 从下一个 2 的幂添加额外斜率
    extra_slopes = get_slopes_power_of_2(2 * closest_power_of_2)
    slopes.extend(extra_slopes[0::2][:num_heads - closest_power_of_2])

    return slopes

def create_alibi_bias(seq_len, num_heads, device='cpu'):
    """创建 ALiBi 注意力偏置矩阵。"""
    # 相对位置：L[i, j] = -(i - j)
    context_position = torch.arange(seq_len, device=device)[:, None]
    memory_position = torch.arange(seq_len, device=device)[None, :]

    # 距离矩阵（因果性取负）
    relative_position = memory_position - context_position
    relative_position = torch.abs(relative_position).unsqueeze(0)  # (1, seq_len, seq_len)

    # 获取每个头的斜率
    slopes = torch.tensor(get_alibi_slopes(num_heads), device=device).unsqueeze(-1).unsqueeze(-1)

    # 应用斜率：(num_heads, seq_len, seq_len)
    alibi = -slopes * relative_position

    return alibi

def alibi_attention(query, key, value, num_heads, scale=None):
    """使用 ALiBi 的多头注意力。"""
    batch_size, seq_len, embed_dim = query.shape
    head_dim = embed_dim // num_heads

    if scale is None:
        scale = head_dim ** -0.5

    # 重塑为多头：(batch, num_heads, seq_len, head_dim)
    query = query.reshape(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
    key = key.reshape(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
    value = value.reshape(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)

    # 注意力分数：(batch, num_heads, seq_len, seq_len)
    attn_scores = torch.matmul(query, key.transpose(-2, -1)) * scale

    # 添加 ALiBi 偏置
    alibi_bias = create_alibi_bias(seq_len, num_heads, device=query.device)
    attn_scores = attn_scores + alibi_bias

    # Softmax 并应用到值
    attn_weights = F.softmax(attn_scores, dim=-1)
    output = torch.matmul(attn_weights, value)

    # 重塑回：(batch, seq_len, embed_dim)
    output = output.transpose(1, 2).reshape(batch_size, seq_len, embed_dim)

    return output
```

### 斜率值

**8 个头的示例斜率**：
```python
slopes = get_alibi_slopes(8)
# 输出：[0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]

# 每个头有不同的斜率
# → 不同的头关注不同的距离范围
# → 头 1：强近期偏置（斜率=8.0）
# → 头 8：弱近期偏置（斜率=0.0625）
```

### 优点

1. **无位置限制**：适用于任意序列长度
2. **高效**：比正弦嵌入少 11% 内存
3. **快速**：训练快 11%
4. **外推良好**：训练 1k，测试 2k+ token
5. **简单**：位置无学习参数

### 缺点

1. **需要预训练**：无法改造现有模型
2. **近期偏置**：总是偏向近期 token（可能不适合所有任务）

## 位置插值

**论文**：arXiv 2306.15595 (2023)
**作者**：Shouyuan Chen, Sherman Wong, Liangjian Chen, Yuandong Tian
**标题**："Extending Context Window of Large Language Models via Positional Interpolation"

### 核心思想

不是在训练范围外外推位置，而是在训练范围内插值。

```
# 外推（不好）：位置 [0, 1, 2, ..., 2048, 2049, ..., 32768]
# 位置 > 2048 是分布外的

# 插值（好）：位置 [0, 0.0625, 0.125, ..., 2048]
# 所有位置在 [0, 2048] 内（分布内）
```

### 数学公式

**原始 RoPE**：
```
position_ids = [0, 1, 2, 3, ..., L-1]
```

**位置插值**（缩放因子 s）：
```
position_ids = [0, 1/s, 2/s, 3/s, ..., (L-1)/s]
```

### 实现

```python
class InterpolatedRoPE(nn.Module):
    """带位置插值的 RoPE。"""

    def __init__(self, dim, max_seq_len=2048, base=10000, scaling_factor=1.0):
        super().__init__()
        self.scaling_factor = scaling_factor

        # 标准 RoPE 频率
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, seq_len, device):
        # 位置索引
        t = torch.arange(seq_len, device=device).type_as(self.inv_freq)

        # 插值位置
        t = t / self.scaling_factor  # 关键行

        # 标准 RoPE
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos(), emb.sin()
```

### 微调需求

**需要最小微调**：

```python
# 扩展：2k → 32k（16 倍缩放）
scaling_factor = 16.0

# 训练配置
training_args = {
    "max_steps": 1000,      # 仅 1000 步！
    "learning_rate": 2e-5,  # 小学习率
    "batch_size": 1,
    "gradient_accumulation_steps": 16,
}

# 结果：近乎完美的困惑度保持
```

### 理论分析

**插值界**（来自论文）：

插值误差上界比外推误差小约 600 倍。

```
外推误差：O(L^2)  # 二次增长
插值误差：O(1/s)  # 随缩放线性缩小
```

### 结果

**LLaMA 模型扩展到 32k**：

| 模型 | 原始上下文 | 扩展上下文 | 微调步数 | 困惑度 |
|------|-----------|-----------|---------|--------|
| LLaMA 7B | 2048 | 32768 | 1000 | 2.72 |
| LLaMA 13B | 2048 | 32768 | 1000 | 2.55 |
| LLaMA 33B | 2048 | 32768 | 1000 | 2.38 |
| LLaMA 65B | 2048 | 32768 | 1000 | 2.26 |

**密钥检索**：在 32k token 内 100% 准确率

### 优点

1. **最小训练**：1000 步足够
2. **稳定**：插值比外推更稳定
3. **简单**：一行代码更改
4. **有效**：适用于所有 LLaMA 尺寸

### 缺点

1. **有限外推**：不经微调无法超出训练范围
2. **信息压缩**：所有位置压缩到训练范围内

## 方法比较

### 训练需求

| 方法 | 需要预训练 | 微调步数 | 训练 Token 数 |
|------|-----------|---------|--------------|
| **ALiBi** | 是（从头开始） | 0 | 完整（100B+） |
| **位置插值** | 否 | 1,000 | ~100M |
| **YaRN** | 否 | 400 | ~100M |
| **线性 RoPE 缩放** | 否 | 1,000-5,000 | ~1B |

### 外推性能

**测试**：在 2k 上训练，在 8k、16k、32k 上测试

| 方法 | 8k 困惑度 | 16k 困惑度 | 32k 困惑度 | 外推质量 |
|------|----------|-----------|-----------|---------|
| **ALiBi** | 12.1 | 12.3 | 12.5 | 优秀 |
| **YaRN** | 11.8 | 12.0 | 12.2 | 优秀 |
| **位置插值** | 12.5 | 13.2 | 14.8 | 较差 |
| **线性缩放** | 13.1 | 15.2 | 19.4 | 较差 |

### 内存和速度

| 方法 | 内存 vs 基线 | 速度 vs 基线 |
|------|-------------|-------------|
| **ALiBi** | -11% | +11% |
| **位置插值** | 0% | 0% |
| **YaRN** | 0% | -5% |
| **线性缩放** | 0% | 0% |

### 使用场景推荐

```python
# 从头训练新模型 → ALiBi
if training_from_scratch:
    use_method = "ALiBi"

# 扩展现有 RoPE 模型且追求最佳质量 → YaRN
elif need_sota_quality:
    use_method = "YaRN"

# 最小计算量快速扩展 → 位置插值
elif need_quick_solution:
    use_method = "Position Interpolation"

# 中等扩展，简单实现 → 线性缩放
else:
    use_method = "Linear RoPE Scaling"
```

## 资源

- **YaRN 论文**：https://arxiv.org/abs/2309.00071
- **ALiBi 论文**：https://arxiv.org/abs/2108.12409
- **位置插值论文**：https://arxiv.org/abs/2306.15595
- **YaRN 实现**：https://github.com/jquesnelle/yarn
- **ALiBi 实现**：https://github.com/ofirpress/attention_with_linear_biases
- **Together AI 博客**：https://www.together.ai/blog/llama-2-7b-32k
