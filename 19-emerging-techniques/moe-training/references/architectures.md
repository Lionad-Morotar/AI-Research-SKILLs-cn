# MoE 模型架构

不同混合专家架构及其设计模式的综合指南。

## 目录
- Mixtral 8x7B（Mistral AI）
- DeepSeek-V3（DeepSeek AI）
- Switch Transformers（Google）
- GLaM（Google）
- 比较表

## Mixtral 8x7B（Mistral AI - 2024）

### 架构概述

**参数**：
- 总参数：47B
- 每个 token 激活：13B（8 个专家中的 2 个）
- 每个专家：约 7B 参数

**关键特性**：
- **Top-2 路由**：每个 token 路由到 2 个专家
- **每层 8 个专家**：稀疏激活
- **SMoE 架构**：稀疏混合专家
- **分组查询注意力（GQA）**：高效注意力机制

### 层结构

```python
# Mixtral Transformer 块
class MixtralDecoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size

        # 自注意力
        self.self_attn = MixtralAttention(config)

        # MoE 前馈网络
        self.block_sparse_moe = MixtralSparseMoeBlock(config)

        # 层归一化
        self.input_layernorm = MixtralRMSNorm(config.hidden_size)
        self.post_attention_layernorm = MixtralRMSNorm(config.hidden_size)

    def forward(self, hidden_states, attention_mask=None):
        residual = hidden_states

        # 自注意力
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, attention_mask)
        hidden_states = residual + hidden_states

        # MoE FFN
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.block_sparse_moe(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states
```

### 稀疏 MoE 块

```python
class MixtralSparseMoeBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_dim = config.hidden_size
        self.ffn_dim = config.intermediate_size
        self.num_experts = config.num_local_experts  # 8
        self.top_k = config.num_experts_per_tok       # 2

        # 路由器（门控网络）
        self.gate = nn.Linear(self.hidden_dim, self.num_experts, bias=False)

        # 8 个专家 FFN
        self.experts = nn.ModuleList([
            MixtralBlockSparseTop2MLP(config)
            for _ in range(self.num_experts)
        ])

    def forward(self, hidden_states):
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)

        # 路由器 logits（batch * seq_len, num_experts）
        router_logits = self.gate(hidden_states)

        # Top-2 路由
        routing_weights = F.softmax(router_logits, dim=1)
        routing_weights, selected_experts = torch.topk(
            routing_weights, self.top_k, dim=-1
        )

        # 归一化 top-2 权重使其和为 1
        routing_weights /= routing_weights.sum(dim=-1, keepdim=True)

        # 路由到专家
        final_hidden_states = torch.zeros(
            (batch_size * sequence_length, hidden_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device
        )

        # 处理每个专家
        for expert_idx in range(self.num_experts):
            expert_layer = self.experts[expert_idx]
            idx, top_x = torch.where(selected_experts == expert_idx)

            if idx.shape[0] == 0:
                continue

            # 路由到此专家的 token
            top_x_list = top_x.tolist()
            idx_list = idx.tolist()

            # 当前专家输入
            current_state = hidden_states[None, idx_list].reshape(-1, hidden_dim)
            current_hidden_states = expert_layer(current_state)

            # 用路由分数加权
            current_hidden_states *= routing_weights[idx_list, top_x_list, None]

            # 累加
            final_hidden_states.index_add_(0, idx, current_hidden_states.to(hidden_states.dtype))

        final_hidden_states = final_hidden_states.reshape(batch_size, sequence_length, hidden_dim)
        return final_hidden_states
```

### 专家 FFN

```python
class MixtralBlockSparseTop2MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ffn_dim = config.intermediate_size
        self.hidden_dim = config.hidden_size

        self.w1 = nn.Linear(self.hidden_dim, self.ffn_dim, bias=False)
        self.w2 = nn.Linear(self.ffn_dim, self.hidden_dim, bias=False)
        self.w3 = nn.Linear(self.hidden_dim, self.ffn_dim, bias=False)

        self.act_fn = nn.SiLU()

    def forward(self, hidden_states):
        # SwiGLU 激活
        current_hidden_states = self.act_fn(self.w1(hidden_states)) * self.w3(hidden_states)
        current_hidden_states = self.w2(current_hidden_states)
        return current_hidden_states
```

### 配置

```json
{
  "architectures": ["MixtralForCausalLM"],
  "hidden_size": 4096,
  "intermediate_size": 14336,
  "num_attention_heads": 32,
  "num_hidden_layers": 32,
  "num_key_value_heads": 8,
  "num_local_experts": 8,
  "num_experts_per_tok": 2,
  "vocab_size": 32000,
  "max_position_embeddings": 32768,
  "rms_norm_eps": 1e-5,
  "rope_theta": 1000000.0
}
```

## DeepSeek-V3（DeepSeek AI - 2024 年 12 月）

### 架构概述

**参数**：
- 总参数：671B
- 每个 token 激活：37B
- 模型规模：大规模 MoE

**关键创新**：
1. **DeepSeekMoE**：更细粒度专家与共享专家
2. **多头潜在注意力（MLA）**：减少 KV 缓存内存
3. **无辅助损失负载均衡**：无需辅助损失
4. **多 token 预测（MTP）**：同时预测多个 token

### DeepSeekMoE 架构

```python
class DeepSeekMoE(nn.Module):
    """更细粒度专家与共享专家。"""

    def __init__(self, config):
        super().__init__()
        self.num_experts = config.num_experts  # 更细粒度
        self.num_shared_experts = config.num_shared_experts  # 如 2
        self.num_routed_experts = self.num_experts - self.num_shared_experts
        self.top_k = config.top_k

        # 共享专家（总是激活）
        self.shared_experts = nn.ModuleList([
            FFN(config) for _ in range(self.num_shared_experts)
        ])

        # 路由专家（top-k 激活）
        self.routed_experts = nn.ModuleList([
            FFN(config) for _ in range(self.num_routed_experts)
        ])

        # 仅路由专家的路由器
        self.gate = nn.Linear(config.hidden_size, self.num_routed_experts, bias=False)

    def forward(self, x):
        # 共享专家（总是计算）
        shared_output = sum(expert(x) for expert in self.shared_experts)

        # top-k 路由专家的路由器
        router_logits = self.gate(x)
        routing_weights = F.softmax(router_logits, dim=-1)
        routing_weights, selected_experts = torch.topk(routing_weights, self.top_k, dim=-1)
        routing_weights /= routing_weights.sum(dim=-1, keepdim=True)

        # 路由专家输出
        routed_output = torch.zeros_like(x)
        for i in range(self.top_k):
            expert_idx = selected_experts[:, :, i]
            expert_weight = routing_weights[:, :, i:i+1]
            for eidx in range(self.num_routed_experts):
                mask = (expert_idx == eidx)
                if mask.any():
                    routed_output[mask] += expert_weight[mask] * self.routed_experts[eidx](x[mask])

        # 合并共享和路由
        return shared_output + routed_output
```

### 多头潜在注意力（MLA）

```python
class MultiHeadLatentAttention(nn.Module):
    """用潜在向量压缩 KV 缓存。"""

    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.latent_dim = config.latent_dim  # 压缩维度

        # 投影到潜在空间
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim)
        self.kv_proj = nn.Linear(self.hidden_size, self.latent_dim)  # 压缩！

        # 为注意力解压
        self.k_decompress = nn.Linear(self.latent_dim, self.num_heads * self.head_dim)
        self.v_decompress = nn.Linear(self.latent_dim, self.num_heads * self.head_dim)

        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size)

    def forward(self, hidden_states, past_key_value=None):
        batch_size, seq_len, _ = hidden_states.shape

        # 查询
        q = self.q_proj(hidden_states)
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # 将 KV 压缩到潜在空间
        kv_latent = self.kv_proj(hidden_states)  # (batch, seq, latent_dim)

        # 在缓存中存储压缩的 KV（巨大内存节省！）
        if past_key_value is not None:
            kv_latent = torch.cat([past_key_value, kv_latent], dim=1)

        # 为注意力解压
        k = self.k_decompress(kv_latent)
        v = self.v_decompress(kv_latent)
        k = k.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)

        # 注意力
        attn_output = F.scaled_dot_product_attention(q, k, v)
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, -1)

        return self.o_proj(attn_output), kv_latent
```

### 无辅助损失负载均衡

```python
# DeepSeek-V3 使用偏置项而非辅助损失
class DeepSeekRouter(nn.Module):
    def __init__(self, hidden_size, num_experts):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_experts, hidden_size))
        self.bias = nn.Parameter(torch.zeros(num_experts))  # 负载均衡偏置！

        # 初始化
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x):
        # 带负载均衡偏置的路由器
        logits = F.linear(x, self.weight, self.bias)
        return logits
```

## Switch Transformers（Google - 2021）

### 架构概述

**关键创新**：最简单的 MoE - Top-1 路由

**参数**：
- Switch-C：1.6T 参数
- 每个 token 激活：约 10B

### Top-1 路由

```python
class SwitchTransformersTop1Router(nn.Module):
    """最简单的路由：每个 token 一个专家。"""

    def __init__(self, config):
        super().__init__()
        self.num_experts = config.num_experts
        self.expert_capacity = config.expert_capacity

        # 路由器
        self.classifier = nn.Linear(config.d_model, config.num_experts)

    def forward(self, hidden_states):
        # 路由器 logits
        router_logits = self.classifier(hidden_states)

        # 为负载均衡添加噪声（训练期间）
        if self.training:
            router_logits += torch.randn_like(router_logits) * config.router_jitter_noise

        # Top-1：Argmax（硬路由）
        router_probs = F.softmax(router_logits, dim=-1)
        expert_index = torch.argmax(router_probs, dim=-1)

        # 专家容量：如果专家已满则丢弃 token
        expert_mask = F.one_hot(expert_index, self.num_experts)
        expert_capacity_mask = self._get_capacity_mask(expert_mask)

        return expert_index, expert_mask, expert_capacity_mask

    def _get_capacity_mask(self, expert_mask):
        """强制执行专家容量限制。"""
        # 统计每个专家的 token 数
        tokens_per_expert = expert_mask.sum(dim=0)

        # 标记超出容量的 token
        capacity_mask = tokens_per_expert < self.expert_capacity
        return capacity_mask
```

### 负载均衡损失

```python
def switch_load_balancing_loss(router_probs, expert_indices, num_experts):
    """鼓励均匀专家使用的辅助损失。"""
    # 分配给每个专家的概率质量比例
    router_prob_per_expert = router_probs.mean(dim=0)  # (num_experts,)

    # 路由到每个专家的 token 比例
    expert_counts = F.one_hot(expert_indices, num_experts).float().mean(dim=0)

    # 损失：num_experts * sum(prob_mass * token_fraction)
    # 当两者都均匀（1/num_experts）时最小化
    loss = num_experts * (router_prob_per_expert * expert_counts).sum()

    return loss
```

## 架构比较表

| 模型 | 总参数 | 激活参数 | 路由 | 专家/层 | Top-K | 关键创新 |
|------|--------|---------|------|---------|-------|---------|
| **Mixtral 8x7B** | 47B | 13B | Top-2 | 8 | 2 | 平衡 top-2、GQA |
| **DeepSeek-V3** | 671B | 37B | Top-K | 多 | 可变 | MLA、共享专家、无辅助损失 |
| **Switch-C** | 1.6T | ~10B | Top-1 | 2048 | 1 | 最简单路由 |
| **GLaM** | 1.2T | ~97B | Top-2 | 64 | 2 | 容量因子调优 |

## 设计模式

### 模式 1：共享 + 路由专家（DeepSeek）

```python
# 最适合：确保某些专家总是激活
output = shared_experts(x) + routed_experts(x)
```

**优点**：
- 保证最小计算
- 共享专家学习通用模式
- 路由专家专业化

### 模式 2：纯稀疏路由（Mixtral、Switch）

```python
# 最适合：最大稀疏性和效率
output = sum(weight_i * expert_i(x) for i in top_k)
```

**优点**：
- 最简单实现
- 最大参数效率
- 清晰的专家专业化

### 模式 3：专家选择路由

```python
# 专家选择 token（而非 token 选择专家）
for expert in experts:
    top_k_tokens = expert.select_top_k_tokens(all_tokens)
    expert.process(top_k_tokens)
```

**优点**：
- 完美负载均衡
- 无 token 丢弃
- 每个专家可变 token 数

## 资源

- **Mixtral 论文**：https://arxiv.org/abs/2401.04088
- **DeepSeek-V3**：https://arxiv.org/abs/2412.19437
- **Switch Transformers**：https://arxiv.org/abs/2101.03961
- **GLaM**：https://arxiv.org/abs/2112.06905
