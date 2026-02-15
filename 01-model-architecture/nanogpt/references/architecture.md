# NanoGPT 架构

## 模型结构（约 300 行）

NanoGPT 以极简代码实现了一个简洁的 GPT-2 架构，用于教学目的。

### 完整模型（model.py）

```python
import torch
import torch.nn as nn
from torch.nn import functional as F

class CausalSelfAttention(nn.Module):
    """多头掩码自注意力层。"""

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0

        # 所有头的键、查询、值投影（批处理）
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # 输出投影
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

        # 正则化
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout

        # Flash attention 标志
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')

        if not self.flash:
            # 因果掩码（下三角）
            self.register_buffer("bias", torch.tril(
                torch.ones(config.block_size, config.block_size)
            ).view(1, 1, config.block_size, config.block_size))

    def forward(self, x):
        B, T, C = x.size()  # 批次大小、序列长度、嵌入维度

        # 批量计算所有头的 Q、K、V
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)

        # 为多头注意力重塑形状
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)

        # 注意力计算
        if self.flash:
            # Flash Attention（PyTorch 2.0+）
            y = torch.nn.functional.scaled_dot_product_attention(
                q, k, v,
                attn_mask=None,
                dropout_p=self.dropout if self.training else 0,
                is_causal=True
            )
        else:
            # 手动注意力实现
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float('-inf'))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v  # (B, nh, T, hs)

        # 重组所有头的输出
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        # 输出投影
        y = self.resid_dropout(self.c_proj(y))
        return y


class MLP(nn.Module):
    """前馈网络（2层，使用 GELU 激活函数）。"""

    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):
    """Transformer 块（注意力 + MLP，带残差连接）。"""

    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))  # Pre-norm + 残差
        x = x + self.mlp(self.ln_2(x))   # Pre-norm + 残差
        return x


@dataclass
class GPTConfig:
    """GPT 模型配置。"""
    block_size: int = 1024    # 最大序列长度
    vocab_size: int = 50304   # GPT-2 词表大小（50257 向上取整以提高效率）
    n_layer: int = 12         # 层数
    n_head: int = 12          # 注意力头数
    n_embd: int = 768         # 嵌入维度
    dropout: float = 0.0      # Dropout 比率
    bias: bool = True         # 在 Linear 和 LayerNorm 层中使用偏置


class GPT(nn.Module):
    """GPT 语言模型。"""

    def __init__(self, config):
        super().__init__()
        assert config.vocab_size is not None
        assert config.block_size is not None
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),  # Token 嵌入
            wpe=nn.Embedding(config.block_size, config.n_embd),  # 位置嵌入
            drop=nn.Dropout(config.dropout),
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f=nn.LayerNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # 权重绑定（共享嵌入和输出投影）
        self.transformer.wte.weight = self.lm_head.weight

        # 初始化权重
        self.apply(self._init_weights)
        # 对残差投影应用特殊的缩放初始化
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02/math.sqrt(2 * config.n_layer))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        device = idx.device
        b, t = idx.size()
        assert t <= self.config.block_size, f"无法前向传播序列长度 {t}，最大为 {self.config.block_size}"

        # 生成位置索引
        pos = torch.arange(0, t, dtype=torch.long, device=device).unsqueeze(0)  # (1, t)

        # 前向传播 GPT 模型
        tok_emb = self.transformer.wte(idx)  # Token 嵌入 (b, t, n_embd)
        pos_emb = self.transformer.wpe(pos)  # 位置嵌入 (1, t, n_embd)
        x = self.transformer.drop(tok_emb + pos_emb)

        for block in self.transformer.h:
            x = block(x)

        x = self.transformer.ln_f(x)

        if targets is not None:
            # 训练模式：计算损失
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        else:
            # 推理模式：仅计算最后一个 token 的 logits
            logits = self.lm_head(x[:, [-1], :])  # (b, 1, vocab_size)
            loss = None

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """自回归生成新 token。"""
        for _ in range(max_new_tokens):
            # 如需要则裁剪上下文
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]

            # 前向传播
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature  # 按温度缩放

            # 可选：将 logits 裁剪为 top k
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')

            # 从分布中采样
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)

            # 追加到序列
            idx = torch.cat((idx, idx_next), dim=1)

        return idx
```

## 关键设计决策

### 1. Pre-Norm 与 Post-Norm

**NanoGPT 使用 Pre-Norm**（LayerNorm 在子层之前）：

```python
# Pre-norm (NanoGPT)
x = x + attn(ln(x))
x = x + mlp(ln(x))

# Post-norm (原始 Transformer)
x = ln(x + attn(x))
x = ln(x + mlp(x))
```

**为什么使用 Pre-Norm？**
- 训练更稳定（不会出现梯度爆炸）
- 用于 GPT-2、GPT-3
- 是大语言模型的标准做法

### 2. 权重绑定

**嵌入层和输出层共享权重**：

```python
self.transformer.wte.weight = self.lm_head.weight
```

**为什么？**
- 减少参数量：节省 `vocab_size × n_embd`
- 改善训练效果（相同的语义空间）
- GPT-2 的标准做法

### 3. 缩放残差初始化

```python
# 按层深度缩小残差投影
std = 0.02 / math.sqrt(2 * n_layer)
torch.nn.init.normal_(c_proj.weight, mean=0.0, std=std)
```

**为什么？**
- 防止深层网络中的梯度爆炸
- 每个残差路径贡献大致相等
- 来自 GPT-2 论文

### 4. Flash Attention

```python
if hasattr(torch.nn.functional, 'scaled_dot_product_attention'):
    # 使用 PyTorch 2.0 Flash Attention（快 2 倍！）
    y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
else:
    # 回退到手动注意力实现
    att = (q @ k.T) / sqrt(d)
    att = masked_fill(att, causal_mask, -inf)
    y = softmax(att) @ v
```

**加速效果**：速度快 2 倍，精度相同

## 模型规格

| 模型 | n_layer | n_head | n_embd | 参数量 | 配置名称 |
|-------|---------|--------|--------|--------|-------------|
| GPT-2 Small | 12 | 12 | 768 | 124M | `gpt2` |
| GPT-2 Medium | 24 | 16 | 1024 | 350M | `gpt2-medium` |
| GPT-2 Large | 36 | 20 | 1280 | 774M | `gpt2-large` |
| GPT-2 XL | 48 | 25 | 1600 | 1558M | `gpt2-xl` |

**NanoGPT 默认配置**（Shakespeare）：
```python
config = GPTConfig(
    block_size=256,   # 字符级模型的短上下文
    vocab_size=65,    # 小词表（a-z, A-Z, 标点符号）
    n_layer=6,        # 浅层网络
    n_head=6,
    n_embd=384,       # 小嵌入
    dropout=0.2       # 正则化
)
# 总计：约 1000 万参数
```

## 注意力可视化

```python
# 每个 token 关注的内容（下三角）
# Token t 只能关注 token 0...t

注意力模式（因果掩码）:
    t=0  t=1  t=2  t=3
t=0  ✓    -    -    -
t=1  ✓    ✓    -    -
t=2  ✓    ✓    ✓    -
t=3  ✓    ✓    ✓    ✓

# 防止通过查看未来 token "作弊"
```

## 残差流

**通过残差的信息流动**：

```python
# 输入
x = token_emb + pos_emb

# 块 1
x = x + attn_1(ln(x))   # 注意力添加到残差
x = x + mlp_1(ln(x))    # MLP 添加到残差

# 块 2
x = x + attn_2(ln(x))
x = x + mlp_2(ln(x))

# ...（对所有层重复）

# 输出
logits = lm_head(ln(x))
```

**关键洞察**：每一层细化表示，残差保留梯度

## 分词

### 字符级（Shakespeare）

```python
# data/shakespeare_char/prepare.py
text = open('input.txt', 'r').read()
chars = sorted(list(set(text)))  # ['!', ',', '.', 'A', 'B', ..., 'z']
vocab_size = len(chars)  # 65

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

# 编码
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

data = torch.tensor(encode(text), dtype=torch.long)
```

### BPE（GPT-2）

```python
# data/openwebtext/prepare.py
import tiktoken

enc = tiktoken.get_encoding("gpt2")  # GPT-2 BPE 分词器
vocab_size = enc.n_vocab  # 50257

# 编码
tokens = enc.encode_ordinary("Hello world")  # [15496, 995]

# 解码
text = enc.decode(tokens)  # "Hello world"
```

## 资源

- **GitHub**: https://github.com/karpathy/nanoGPT ⭐ 48,000+
- **视频**: "Let's build GPT" by Andrej Karpathy
- **论文**: "Attention is All You Need" (Vaswani et al.)
- **论文**: "Language Models are Unsupervised Multitask Learners" (GPT-2)
- **代码解析**: https://github.com/karpathy/nanoGPT/blob/master/ARCHITECTURE.md
