---
name: transformer-lens-interpretability
description: Provides guidance for mechanistic interpretability research using TransformerLens to inspect and manipulate transformer internals via HookPoints and activation caching. Use when reverse-engineering model algorithms, studying attention patterns, or performing activation patching experiments.
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [Mechanistic Interpretability, TransformerLens, Activation Patching, Circuit Analysis]
dependencies: [transformer-lens>=2.0.0, torch>=2.0.0]
---

# TransformerLens: Transformer 的机制可解释性

TransformerLens 是用于 GPT 风格语言模型机制可解释性研究的事实标准库。由 Neel Nanda 创建并由 Bryce Meyer 维护，它提供了简洁的接口，通过在每个激活上的 HookPoints 来检查和操作模型内部结构。

**GitHub**: [TransformerLensOrg/TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) (2,900+ stars)

## 何时使用 TransformerLens

**在以下情况下使用 TransformerLens：**
- 逆向工程训练期间学习到的算法
- 执行激活修补/因果追踪实验
- 研究注意力模式和信息流
- 分析电路（例如，归纳头、IOI 电路）
- 缓存和检查中间激活
- 应用直接 logit 归因

**在以下情况下考虑替代方案：**
- 需要处理非 Transformer 架构 → 使用 **nnsight** 或 **pyvene**
- 想要训练/分析稀疏自编码器 → 使用 **SAELens**
- 需要在大型模型上进行远程执行 → 使用 **nnsight** 配合 NDIF
- 想要更高级的因果干预抽象 → 使用 **pyvene**

## 安装

```bash
pip install transformer-lens
```

安装开发版本：
```bash
pip install git+https://github.com/TransformerLensOrg/TransformerLens
```

## 核心概念

### HookedTransformer

主要的类，在每个激活上用 HookPoints 包装 Transformer 模型：

```python
from transformer_lens import HookedTransformer

# 加载模型
model = HookedTransformer.from_pretrained("gpt2-small")

# 对于门控模型 (LLaMA, Mistral)
import os
os.environ["HF_TOKEN"] = "your_token"
model = HookedTransformer.from_pretrained("meta-llama/Llama-2-7b-hf")
```

### 支持的模型 (50+)

| 系列 | 模型 |
|--------|--------|
| GPT-2 | gpt2, gpt2-medium, gpt2-large, gpt2-xl |
| LLaMA | llama-7b, llama-13b, llama-2-7b, llama-2-13b |
| EleutherAI | pythia-70m 到 pythia-12b, gpt-neo, gpt-j-6b |
| Mistral | mistral-7b, mixtral-8x7b |
| 其他 | phi, qwen, opt, gemma |

### 激活缓存

运行模型并缓存所有中间激活：

```python
# 获取所有激活
tokens = model.to_tokens("The Eiffel Tower is in")
logits, cache = model.run_with_cache(tokens)

# 访问特定激活
residual = cache["resid_post", 5]  # 第 5 层残差流
attn_pattern = cache["pattern", 3]  # 第 3 层注意力模式
mlp_out = cache["mlp_out", 7]  # 第 7 层 MLP 输出

# 过滤要缓存的激活（节省内存）
logits, cache = model.run_with_cache(
    tokens,
    names_filter=lambda name: "resid_post" in name
)
```

### ActivationCache 键

| 键模式 | 形状 | 描述 |
|-------------|-------|-------------|
| `resid_pre, layer` | [batch, pos, d_model] | 注意力之前的残差 |
| `resid_mid, layer` | [batch, pos, d_model] | 注意力之后的残差 |
| `resid_post, layer` | [batch, pos, d_model] | MLP 之后的残差 |
| `attn_out, layer` | [batch, pos, d_model] | 注意力输出 |
| `mlp_out, layer` | [batch, pos, d_model] | MLP 输出 |
| `pattern, layer` | [batch, head, q_pos, k_pos] | 注意力模式（softmax 后） |
| `q, layer` | [batch, pos, head, d_head] | Query 向量 |
| `k, layer` | [batch, pos, head, d_head] | Key 向量 |
| `v, layer` | [batch, pos, head, d_head] | Value 向量 |

## 工作流 1：激活修补（因果追踪）

通过将干净激活修补到损坏运行中，识别哪些激活因果影响模型输出。

### 分步指南

```python
from transformer_lens import HookedTransformer, patching
import torch

model = HookedTransformer.from_pretrained("gpt2-small")

# 1. 定义干净和损坏的提示
clean_prompt = "The Eiffel Tower is in the city of"
corrupted_prompt = "The Colosseum is in the city of"

clean_tokens = model.to_tokens(clean_prompt)
corrupted_tokens = model.to_tokens(corrupted_prompt)

# 2. 获取干净激活
_, clean_cache = model.run_with_cache(clean_tokens)

# 3. 定义指标（例如，logit 差异）
paris_token = model.to_single_token(" Paris")
rome_token = model.to_single_token(" Rome")

def metric(logits):
    return logits[0, -1, paris_token] - logits[0, -1, rome_token]

# 4. 修补每个位置和层
results = torch.zeros(model.cfg.n_layers, clean_tokens.shape[1])

for layer in range(model.cfg.n_layers):
    for pos in range(clean_tokens.shape[1]):
        def patch_hook(activation, hook):
            activation[0, pos] = clean_cache[hook.name][0, pos]
            return activation

        patched_logits = model.run_with_hooks(
            corrupted_tokens,
            fwd_hooks=[(f"blocks.{layer}.hook_resid_post", patch_hook)]
        )
        results[layer, pos] = metric(patched_logits)

# 5. 可视化结果（层 x 位置热力图）
```

### 检查清单
- [ ] 定义差异最小的干净和损坏输入
- [ ] 选择能捕捉行为差异的指标
- [ ] 缓存干净激活
- [ ] 系统地修补每个（层，位置）组合
- [ ] 将结果可视化为热力图
- [ ] 识别因果热点

## 工作流 2：电路分析（间接对象识别）

复现"Interpretability in the Wild"论文中的 IOI 电路发现。

### 分步指南

```python
from transformer_lens import HookedTransformer
import torch

model = HookedTransformer.from_pretrained("gpt2-small")

# IOI 任务: "When John and Mary went to the store, Mary gave a bottle to"
# 模型应该预测 "John"（间接对象）

prompt = "When John and Mary went to the store, Mary gave a bottle to"
tokens = model.to_tokens(prompt)

# 1. 获取基线 logits
logits, cache = model.run_with_cache(tokens)

john_token = model.to_single_token(" John")
mary_token = model.to_single_token(" Mary")

# 2. 计算 logit 差异 (IO - S)
logit_diff = logits[0, -1, john_token] - logits[0, -1, mary_token]
print(f"Logit difference: {logit_diff.item():.3f}")

# 3. 按头进行直接 logit 归因
def get_head_contribution(layer, head):
    # 将头输出投影到 logits
    head_out = cache["z", layer][0, :, head, :]  # [pos, d_head]
    W_O = model.W_O[layer, head]  # [d_head, d_model]
    W_U = model.W_U  # [d_model, vocab]

    # 头对最终位置的 logit 贡献
    contribution = head_out[-1] @ W_O @ W_U
    return contribution[john_token] - contribution[mary_token]

# 4. 映射所有头
head_contributions = torch.zeros(model.cfg.n_layers, model.cfg.n_heads)
for layer in range(model.cfg.n_layers):
    for head in range(model.cfg.n_heads):
        head_contributions[layer, head] = get_head_contribution(layer, head)

# 5. 识别贡献最大的头（名称移动器、备份名称移动器）
```

### 检查清单
- [ ] 设置具有清晰 IO/S token 的任务
- [ ] 计算基线 logit 差异
- [ ] 按注意力头贡献分解
- [ ] 识别关键电路组件（名称移动器、S-抑制、归纳）
- [ ] 用消融实验验证

## 工作流 3：归纳头检测

找到实现 [A][B]...[A] → [B] 模式的归纳头。

```python
from transformer_lens import HookedTransformer
import torch

model = HookedTransformer.from_pretrained("gpt2-small")

# 创建重复序列: [A][B][A] 应该预测 [B]
repeated_tokens = torch.tensor([[1000, 2000, 1000]])  # 任意 token

_, cache = model.run_with_cache(repeated_tokens)

# 归纳头从最终的 [A] 注意到第一个 [B]
# 检查从位置 2 到位置 1 的注意力
induction_scores = torch.zeros(model.cfg.n_layers, model.cfg.n_heads)

for layer in range(model.cfg.n_layers):
    pattern = cache["pattern", layer][0]  # [head, q_pos, k_pos]
    # 从位置 2 到位置 1 的注意力
    induction_scores[layer] = pattern[:, 2, 1]

# 高分数的头是归纳头
top_heads = torch.topk(induction_scores.flatten(), k=5)
```

## 常见问题与解决方案

### 问题：调试后 Hook 仍然存在
```python
# 错误：旧的 hook 仍然活跃
model.run_with_hooks(tokens, fwd_hooks=[...])  # 调试，添加新 hook
model.run_with_hooks(tokens, fwd_hooks=[...])  # 旧的 hook 还在那里！

# 正确：始终重置 hook
model.reset_hooks()
model.run_with_hooks(tokens, fwd_hooks=[...])
```

### 问题：分词陷阱
```python
# 错误：假设一致的分词
model.to_tokens("Tim")  # 单个 token
model.to_tokens("Neel")  # 变成 "Ne" + "el"（两个 token！）

# 正确：明确检查分词
tokens = model.to_tokens("Neel", prepend_bos=False)
print(model.to_str_tokens(tokens))  # ['Ne', 'el']
```

### 问题：分析中忽略 LayerNorm
```python
# 错误：忽略 LayerNorm
pre_activation = residual @ model.W_in[layer]

# 正确：包含 LayerNorm
ln_scale = model.blocks[layer].ln2.w
ln_out = model.blocks[layer].ln2(residual)
pre_activation = ln_out @ model.W_in[layer]
```

### 问题：大模型内存爆炸
```python
# 使用选择性缓存
logits, cache = model.run_with_cache(
    tokens,
    names_filter=lambda n: "resid_post" in n or "pattern" in n,
    device="cpu"  # 在 CPU 上缓存
)
```

## 核心类参考

| 类 | 用途 |
|-------|---------|
| `HookedTransformer` | 带 hook 的主模型包装器 |
| `ActivationCache` | 类字典的激活缓存 |
| `HookedTransformerConfig` | 模型配置 |
| `FactoredMatrix` | 高效的分解矩阵运算 |

## 与 SAELens 集成

TransformerLens 与 SAELens 集成用于稀疏自编码器分析：

```python
from transformer_lens import HookedTransformer
from sae_lens import SAE

model = HookedTransformer.from_pretrained("gpt2-small")
sae = SAE.from_pretrained("gpt2-small-res-jb", "blocks.8.hook_resid_pre")

# 使用 SAE 运行
tokens = model.to_tokens("Hello world")
_, cache = model.run_with_cache(tokens)
sae_acts = sae.encode(cache["resid_pre", 8])
```

## 参考文档

详细的 API 文档、教程和高级用法，请参阅 `references/` 文件夹：

| 文件 | 内容 |
|------|----------|
| [references/README.md](references/README.md) | 概述和快速入门指南 |
| [references/api.md](references/api.md) | HookedTransformer、ActivationCache、HookPoints 的完整 API 参考 |
| [references/tutorials.md](references/tutorials.md) | 激活修补、电路分析、logit lens 的分步教程 |

## 外部资源

### 教程
- [主演示 Notebook](https://transformerlensorg.github.io/TransformerLens/generated/demos/Main_Demo.html)
- [激活修补演示](https://colab.research.google.com/github/TransformerLensOrg/TransformerLens/blob/main/demos/Activation_Patching_in_TL_Demo.ipynb)
- [ARENA 机制可解释性课程](https://arena-foundation.github.io/ARENA/) - 200+ 小时的教程

### 论文
- [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)
- [In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)
- [Interpretability in the Wild (IOI)](https://arxiv.org/abs/2211.00593)

### 官方文档
- [官方文档](https://transformerlensorg.github.io/TransformerLens/)
- [模型属性表](https://transformerlensorg.github.io/TransformerLens/generated/model_properties_table.html)
- [Neel Nanda 的术语表](https://www.neelnanda.io/mechanistic-interpretability/glossary)

## 版本说明

- **v2.0**: 移除 HookedSAE（已移至 SAELens）
- **v3.0 (alpha)**: TransformerBridge 用于加载任何 nn.Module
