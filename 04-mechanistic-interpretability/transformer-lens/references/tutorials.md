# TransformerLens 教程

## 教程 1：基础激活分析

### 目标
了解如何加载模型、缓存激活值并检查模型内部结构。

### 分步指南

```python
from transformer_lens import HookedTransformer
import torch

# 1. 加载模型
model = HookedTransformer.from_pretrained("gpt2-small")
print(f"模型有 {model.cfg.n_layers} 层，{model.cfg.n_heads} 个注意力头")

# 2. 分词输入
prompt = "The capital of France is"
tokens = model.to_tokens(prompt)
print(f"Token 形状: {tokens.shape}")
print(f"字符串 Token: {model.to_str_tokens(prompt)}")

# 3. 带缓存运行
logits, cache = model.run_with_cache(tokens)
print(f"Logits 形状: {logits.shape}")
print(f"缓存键数量: {len(cache.keys())}")

# 4. 检查激活值
for layer in range(model.cfg.n_layers):
    resid = cache["resid_post", layer]
    print(f"层 {layer} 残差范数: {resid.norm().item():.2f}")

# 5. 查看注意力模式
attn = cache["pattern", 0]  # 第 0 层
print(f"注意力形状: {attn.shape}")  # [batch, heads, q_pos, k_pos]

# 6. 获取 top 预测
probs = torch.softmax(logits[0, -1], dim=-1)
top_tokens = probs.topk(5)
for token_id, prob in zip(top_tokens.indices, top_tokens.values):
    print(f"{model.to_string(token_id.unsqueeze(0))}: {prob.item():.3f}")
```

---

## 教程 2：激活修补

### 目标
识别哪些激活值对模型输出有因果影响。

### 概念
1. 在"干净"输入上运行模型，缓存激活值
2. 在"损坏"输入上运行模型
3. 将干净激活值修补到损坏运行中
4. 测量对输出的影响

### 分步指南

```python
from transformer_lens import HookedTransformer
import torch

model = HookedTransformer.from_pretrained("gpt2-small")

# 定义干净和损坏的提示词
clean_prompt = "The Eiffel Tower is in the city of"
corrupted_prompt = "The Colosseum is in the city of"

clean_tokens = model.to_tokens(clean_prompt)
corrupted_tokens = model.to_tokens(corrupted_prompt)

# 获取干净激活值
_, clean_cache = model.run_with_cache(clean_tokens)

# 定义指标
paris_token = model.to_single_token(" Paris")
rome_token = model.to_single_token(" Rome")

def logit_diff(logits):
    """正值 = 模型更偏好 Paris 而非 Rome"""
    return (logits[0, -1, paris_token] - logits[0, -1, rome_token]).item()

# 基线测量
clean_logits = model(clean_tokens)
corrupted_logits = model(corrupted_tokens)
print(f"干净 logit 差: {logit_diff(clean_logits):.3f}")
print(f"损坏 logit 差: {logit_diff(corrupted_logits):.3f}")

# 修补每一层
results = []
for layer in range(model.cfg.n_layers):
    def patch_hook(activation, hook, layer=layer):
        activation[:] = clean_cache["resid_post", layer]
        return activation

    patched_logits = model.run_with_hooks(
        corrupted_tokens,
        fwd_hooks=[(f"blocks.{layer}.hook_resid_post", patch_hook)]
    )
    results.append(logit_diff(patched_logits))
    print(f"层 {layer}: {results[-1]:.3f}")

# 找到最重要的层
best_layer = max(range(len(results)), key=lambda i: results[i])
print(f"\n最重要的层: {best_layer}")
```

### 位置特定修补

```python
import torch

seq_len = clean_tokens.shape[1]
results = torch.zeros(model.cfg.n_layers, seq_len)

for layer in range(model.cfg.n_layers):
    for pos in range(seq_len):
        def patch_hook(activation, hook, layer=layer, pos=pos):
            activation[:, pos, :] = clean_cache["resid_post", layer][:, pos, :]
            return activation

        patched_logits = model.run_with_hooks(
            corrupted_tokens,
            fwd_hooks=[(f"blocks.{layer}.hook_resid_post", patch_hook)]
        )
        results[layer, pos] = logit_diff(patched_logits)

# 可视化为热力图
import matplotlib.pyplot as plt
plt.figure(figsize=(12, 8))
plt.imshow(results.numpy(), aspect='auto', cmap='RdBu')
plt.xlabel('位置')
plt.ylabel('层')
plt.colorbar(label='Logit 差值')
plt.title('激活修补结果')
```

---

## 教程 3：直接 Logit 归因

### 目标
识别哪些组件（注意力头、神经元）对特定预测有贡献。

### 分步指南

```python
from transformer_lens import HookedTransformer
import torch

model = HookedTransformer.from_pretrained("gpt2-small")

prompt = "The capital of France is"
tokens = model.to_tokens(prompt)
logits, cache = model.run_with_cache(tokens)

# 目标 token
target_token = model.to_single_token(" Paris")

# 获取目标词的解嵌入方向
target_direction = model.W_U[:, target_token]  # [d_model]

# 每个注意力头的归因
head_contributions = torch.zeros(model.cfg.n_layers, model.cfg.n_heads)

for layer in range(model.cfg.n_layers):
    # 获取最后位置的每头输出
    z = cache["z", layer][0, -1]  # [n_heads, d_head]

    for head in range(model.cfg.n_heads):
        # 通过 W_O 投影得到对残差的贡献
        head_out = z[head] @ model.W_O[layer, head]  # [d_model]

        # 与目标方向点积
        contribution = (head_out @ target_direction).item()
        head_contributions[layer, head] = contribution

# 找到贡献最大的注意力头
flat_idx = head_contributions.flatten().topk(10)
print("预测 'Paris' 贡献最大的 10 个注意力头:")
for idx, val in zip(flat_idx.indices, flat_idx.values):
    layer = idx.item() // model.cfg.n_heads
    head = idx.item() % model.cfg.n_heads
    print(f"  L{layer}H{head}: {val.item():.3f}")
```

---

## 教程 4：归纳头检测

### 目标
找到实现 [A][B]...[A] → [B] 模式的注意力头。

### 分步指南

```python
from transformer_lens import HookedTransformer
import torch

model = HookedTransformer.from_pretrained("gpt2-small")

# 创建重复序列模式
# 模式: [A][B][C][A] - 模型应该从最后的 A 关注到 B
seq = torch.randint(1000, 5000, (1, 20))
# 重复前半部分
seq[0, 10:] = seq[0, :10]

_, cache = model.run_with_cache(seq)

# 对于归纳头: 位置 i 应该关注位置 (i - seq_len/2 + 1)
# 在位置 10 (第二个 A)，应该关注位置 1 (第一个 B)

induction_scores = torch.zeros(model.cfg.n_layers, model.cfg.n_heads)

for layer in range(model.cfg.n_layers):
    pattern = cache["pattern", layer][0]  # [heads, q_pos, k_pos]

    # 检查从重复位置到第一次出现后位置的关注
    for offset in range(1, 10):
        q_pos = 10 + offset  # 后半部分的位置
        k_pos = offset       # 应该关注前半部分的对应位置

        # 对"正确"位置的平均注意力
        induction_scores[layer] += pattern[:, q_pos, k_pos]

    induction_scores[layer] /= 9  # 对偏移量取平均

# 找到 top 归纳头
print("top 归纳头:")
for layer in range(model.cfg.n_layers):
    for head in range(model.cfg.n_heads):
        score = induction_scores[layer, head].item()
        if score > 0.3:
            print(f"  L{layer}H{head}: {score:.3f}")
```

---

## 教程 5：Logit Lens

### 目标
查看模型在最终解嵌入之前每一层"相信"什么。

### 分步指南

```python
from transformer_lens import HookedTransformer
import torch

model = HookedTransformer.from_pretrained("gpt2-small")

prompt = "The quick brown fox jumps over the lazy"
tokens = model.to_tokens(prompt)
logits, cache = model.run_with_cache(tokens)

# 获取每层的累积残差
# 应用 LayerNorm 以匹配解嵌入所看到的内容
accumulated = cache.accumulated_resid(layer=None, incl_mid=False, apply_ln=True)
# 形状: [n_layers + 1, batch, pos, d_model]

# 投影到词表
layer_logits = accumulated @ model.W_U  # [n_layers + 1, batch, pos, d_vocab]

# 查看最后位置的预测
print("逐层预测最后一个 token:")
for layer in range(model.cfg.n_layers + 1):
    probs = torch.softmax(layer_logits[layer, 0, -1], dim=-1)
    top_token = probs.argmax()
    top_prob = probs[top_token].item()
    print(f"层 {layer}: {model.to_string(top_token.unsqueeze(0))!r} ({top_prob:.3f})")
```

---

## 教程 6：通过激活加法进行引导

### 目标
添加引导向量来改变模型行为。

### 分步指南

```python
from transformer_lens import HookedTransformer
import torch

model = HookedTransformer.from_pretrained("gpt2-small")

# 获取对比提示词的激活值
positive_prompt = "I love this! It's absolutely wonderful and"
negative_prompt = "I hate this! It's absolutely terrible and"

_, pos_cache = model.run_with_cache(model.to_tokens(positive_prompt))
_, neg_cache = model.run_with_cache(model.to_tokens(negative_prompt))

# 计算引导向量（正向 - 负向方向）
layer = 6
steering_vector = (
    pos_cache["resid_post", layer].mean(dim=1) -
    neg_cache["resid_post", layer].mean(dim=1)
)

# 带引导生成
test_prompt = "The movie was"
test_tokens = model.to_tokens(test_prompt)

def steer_hook(activation, hook):
    activation += 2.0 * steering_vector
    return activation

# 无引导
normal_output = model.generate(test_tokens, max_new_tokens=20)
print(f"正常: {model.to_string(normal_output[0])}")

# 带正向引导
steered_output = model.generate(
    test_tokens,
    max_new_tokens=20,
    fwd_hooks=[(f"blocks.{layer}.hook_resid_post", steer_hook)]
)
print(f"引导后: {model.to_string(steered_output[0])}")
```

---

## 外部资源

### 官方教程
- [Main Demo](https://transformerlensorg.github.io/TransformerLens/generated/demos/Main_Demo.html)
- [Exploratory Analysis](https://transformerlensorg.github.io/TransformerLens/generated/demos/Exploratory_Analysis_Demo.html)
- [Activation Patching Demo](https://colab.research.google.com/github/TransformerLensOrg/TransformerLens/blob/main/demos/Activation_Patching_in_TL_Demo.ipynb)

### ARENA 课程
200+ 小时综合课程: https://arena-foundation.github.io/ARENA/

### Neel Nanda 的资源
- [Getting Started in Mech Interp](https://www.neelnanda.io/mechanistic-interpretability/getting-started)
- [Mech Interp Glossary](https://www.neelnanda.io/mechanistic-interpretability/glossary)
- [YouTube Channel](https://www.youtube.com/@neelnanda)
