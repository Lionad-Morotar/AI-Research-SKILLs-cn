---
name: nnsight-remote-interpretability
description: Provides guidance for interpreting and manipulating neural network internals using nnsight with optional NDIF remote execution. Use when needing to run interpretability experiments on massive models (70B+) without local GPU resources, or when working with any PyTorch architecture.
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [nnsight, NDIF, Remote Execution, Mechanistic Interpretability, Model Internals]
dependencies: [nnsight>=0.5.0, torch>=2.0.0]
---

# nnsight: 透明访问神经网络内部

nnsight (/ɛn.saɪt/) 使研究人员能够解释和操作任何 PyTorch 模型的内部结构，并具有在本地小模型或通过 NDIF 在远程大模型（70B+）上运行相同代码的独特能力。

**GitHub**: [ndif-team/nnsight](https://github.com/ndif-team/nnsight) (730+ stars)
**论文**: [NNsight and NDIF: Democratizing Access to Foundation Model Internals](https://arxiv.org/abs/2407.14561) (ICLR 2025)

## 核心价值主张

**一次编写，到处运行**: 相同的可解释性代码可在本地的 GPT-2 或远程的 Llama-3.1-405B 上运行。只需切换 `remote=True`。

```python
# 本地执行（小模型）
with model.trace("Hello world"):
    hidden = model.transformer.h[5].output[0].save()

# 远程执行（大模型）- 相同的代码！
with model.trace("Hello world", remote=True):
    hidden = model.model.layers[40].output[0].save()
```

## 何时使用 nnsight

**在以下情况下使用 nnsight:**
- 在对本地 GPU 来说过大的模型（70B、405B）上运行可解释性实验
- 使用任何 PyTorch 架构（transformers、Mamba、自定义模型）
- 执行多 token 生成的干预操作
- 在不同的 prompt 之间共享激活值
- 无需重新实现即可访问完整的模型内部

**在以下情况下考虑替代方案:**
- 您希望跨模型使用一致的 API → 使用 **TransformerLens**
- 您需要声明式、可共享的干预操作 → 使用 **pyvene**
- 您正在训练 SAE → 使用 **SAELens**
- 您只在本地使用小模型 → **TransformerLens** 可能更简单

## 安装

```bash
# 基本安装
pip install nnsight

# 如需 vLLM 支持
pip install "nnsight[vllm]"
```

如需远程 NDIF 执行，请在 [login.ndif.us](https://login.ndif.us) 注册获取 API key。

## 核心概念

### LanguageModel 包装器

```python
from nnsight import LanguageModel

# 加载模型（底层使用 HuggingFace）
model = LanguageModel("openai-community/gpt2", device_map="auto")

# 对于更大的模型
model = LanguageModel("meta-llama/Llama-3.1-8B", device_map="auto")
```

### Tracing 上下文

`trace` 上下文管理器支持延迟执行 - 操作被收集到计算图中：

```python
from nnsight import LanguageModel

model = LanguageModel("gpt2", device_map="auto")

with model.trace("The Eiffel Tower is in") as tracer:
    # 访问任何模块的输出
    hidden_states = model.transformer.h[5].output[0].save()

    # 访问注意力模式
    attn = model.transformer.h[5].attn.attn_dropout.input[0][0].save()

    # 修改激活值
    model.transformer.h[8].output[0][:] = 0  # 将第 8 层置零

    # 获取最终输出
    logits = model.output.save()

# 上下文退出后，访问保存的值
print(hidden_states.shape)  # [batch, seq, hidden]
```

### Proxy 对象

在 `trace` 内部，模块访问返回 Proxy 对象，用于记录操作：

```python
with model.trace("Hello"):
    # 这些都是 Proxy 对象 - 操作被延迟
    h5_out = model.transformer.h[5].output[0]  # Proxy
    h5_mean = h5_out.mean(dim=-1)              # Proxy
    h5_saved = h5_mean.save()                   # 保存以便后续访问
```

## 工作流 1: 激活分析

### 步骤详解

```python
from nnsight import LanguageModel
import torch

model = LanguageModel("gpt2", device_map="auto")

prompt = "The capital of France is"

with model.trace(prompt) as tracer:
    # 1. 从多个层收集激活值
    layer_outputs = []
    for i in range(12):  # GPT-2 有 12 层
        layer_out = model.transformer.h[i].output[0].save()
        layer_outputs.append(layer_out)

    # 2. 获取注意力模式
    attn_patterns = []
    for i in range(12):
        # 访问注意力权重（softmax 之后）
        attn = model.transformer.h[i].attn.attn_dropout.input[0][0].save()
        attn_patterns.append(attn)

    # 3. 获取最终 logits
    logits = model.output.save()

# 4. 在上下文外分析
for i, layer_out in enumerate(layer_outputs):
    print(f"Layer {i} output shape: {layer_out.shape}")
    print(f"Layer {i} norm: {layer_out.norm().item():.3f}")

# 5. 找出 top 预测
probs = torch.softmax(logits[0, -1], dim=-1)
top_tokens = probs.topk(5)
for token, prob in zip(top_tokens.indices, top_tokens.values):
    print(f"{model.tokenizer.decode(token)}: {prob.item():.3f}")
```

### 检查清单
- [ ] 使用 LanguageModel 包装器加载模型
- [ ] 使用 trace 上下文进行操作
- [ ] 对上下文后需要的值调用 `.save()`
- [ ] 在上下文外访问保存的值
- [ ] 使用 `.shape`、`.norm()` 等进行分析

## 工作流 2: 激活修补

### 步骤详解

```python
from nnsight import LanguageModel
import torch

model = LanguageModel("gpt2", device_map="auto")

clean_prompt = "The Eiffel Tower is in"
corrupted_prompt = "The Colosseum is in"

# 1. 获取干净的激活值
with model.trace(clean_prompt) as tracer:
    clean_hidden = model.transformer.h[8].output[0].save()

# 2. 将干净激活值修补到损坏的运行中
with model.trace(corrupted_prompt) as tracer:
    # 用干净激活值替换第 8 层输出
    model.transformer.h[8].output[0][:] = clean_hidden

    patched_logits = model.output.save()

# 3. 比较预测
paris_token = model.tokenizer.encode(" Paris")[0]
rome_token = model.tokenizer.encode(" Rome")[0]

patched_probs = torch.softmax(patched_logits[0, -1], dim=-1)
print(f"Paris prob: {patched_probs[paris_token].item():.3f}")
print(f"Rome prob: {patched_probs[rome_token].item():.3f}")
```

### 系统性修补扫描

```python
def patch_layer_position(layer, position, clean_cache, corrupted_prompt):
    """从干净到损坏修补单个层/位置。"""
    with model.trace(corrupted_prompt) as tracer:
        # 获取当前激活值
        current = model.transformer.h[layer].output[0]

        # 只修补特定位置
        current[:, position, :] = clean_cache[layer][:, position, :]

        logits = model.output.save()

    return logits

# 扫描所有层和位置
results = torch.zeros(12, seq_len)
for layer in range(12):
    for pos in range(seq_len):
        logits = patch_layer_position(layer, pos, clean_hidden, corrupted)
        results[layer, pos] = compute_metric(logits)
```

## 工作流 3: 使用 NDIF 进行远程执行

在不需要本地 GPU 的情况下，在大模型上运行相同的实验。

### 步骤详解

```python
from nnsight import LanguageModel

# 1. 加载大模型（将远程运行）
model = LanguageModel("meta-llama/Llama-3.1-70B")

# 2. 相同代码，只需添加 remote=True
with model.trace("The meaning of life is", remote=True) as tracer:
    # 访问 70B 模型的内部！
    layer_40_out = model.model.layers[40].output[0].save()
    logits = model.output.save()

# 3. 结果从 NDIF 返回
print(f"Layer 40 shape: {layer_40_out.shape}")

# 4. 带干预的生成
with model.trace(remote=True) as tracer:
    with tracer.invoke("What is 2+2?"):
        # 在生成过程中干预
        model.model.layers[20].output[0][:, -1, :] *= 1.5

    output = model.generate(max_new_tokens=50)
```

### NDIF 设置

1. 在 [login.ndif.us](https://login.ndif.us) 注册
2. 获取 API key
3. 设置环境变量或传递给 nnsight:

```python
import os
os.environ["NDIF_API_KEY"] = "your_key"

# 或直接配置
from nnsight import CONFIG
CONFIG.API_KEY = "your_key"
```

### NDIF 上可用的模型

- Llama-3.1-8B, 70B, 405B
- DeepSeek-R1 模型
- 各种开源权重模型（查看 [ndif.us](https://ndif.us) 获取当前列表）

## 工作流 4: 跨 Prompt 激活共享

在单个 trace 中，在不同输入之间共享激活值。

```python
from nnsight import LanguageModel

model = LanguageModel("gpt2", device_map="auto")

with model.trace() as tracer:
    # 第一个 prompt
    with tracer.invoke("The cat sat on the"):
        cat_hidden = model.transformer.h[6].output[0].save()

    # 第二个 prompt - 注入 cat 的激活值
    with tracer.invoke("The dog ran through the"):
        # 在第 6 层用 cat 的激活值替换
        model.transformer.h[6].output[0][:] = cat_hidden
        dog_with_cat = model.output.save()

# dog prompt 现在有了 cat 的内部表示
```

## 工作流 5: 基于梯度的分析

在反向传播过程中访问梯度。

```python
from nnsight import LanguageModel
import torch

model = LanguageModel("gpt2", device_map="auto")

with model.trace("The quick brown fox") as tracer:
    # 保存激活值并启用梯度
    hidden = model.transformer.h[5].output[0].save()
    hidden.retain_grad()

    logits = model.output

    # 计算特定 token 的损失
    target_token = model.tokenizer.encode(" jumps")[0]
    loss = -logits[0, -1, target_token]

    # 反向传播
    loss.backward()

# 访问梯度
grad = hidden.grad
print(f"Gradient shape: {grad.shape}")
print(f"Gradient norm: {grad.norm().item():.3f}")
```

**注意**: vLLM 或远程执行不支持梯度访问。

## 常见问题与解决方案

### 问题: 不同模型的模块路径不同
```python
# GPT-2 结构
model.transformer.h[5].output[0]

# LLaMA 结构
model.model.layers[5].output[0]

# 解决方案: 检查模型结构
print(model._model)  # 查看实际模块名称
```

### 问题: 忘记保存
```python
# 错误: 值在 trace 外不可访问
with model.trace("Hello"):
    hidden = model.transformer.h[5].output[0]  # 没有保存！

print(hidden)  # 错误或错误的值

# 正确: 调用 .save()
with model.trace("Hello"):
    hidden = model.transformer.h[5].output[0].save()

print(hidden)  # 正常工作！
```

### 问题: 远程超时
```python
# 对于长时间操作，增加超时时间
with model.trace("prompt", remote=True, timeout=300) as tracer:
    # 长时间操作...
```

### 问题: 保存大量激活值时的内存问题
```python
# 只保存需要的内容
with model.trace("prompt"):
    # 不要保存所有内容
    for i in range(100):
        model.transformer.h[i].output[0].save()  # 内存消耗大！

    # 更好的做法: 保存特定层
    key_layers = [0, 5, 11]
    for i in key_layers:
        model.transformer.h[i].output[0].save()
```

### 问题: vLLM 梯度限制
```python
# vLLM 不支持梯度
# 使用标准执行进行梯度分析
model = LanguageModel("gpt2", device_map="auto")  # 不是 vLLM
```

## 核心 API 参考

| 方法/属性 | 用途 |
|-----------------|---------|
| `model.trace(prompt, remote=False)` | 启动 tracing 上下文 |
| `proxy.save()` | 保存值以便在 trace 后访问 |
| `proxy[:]` | 切片/索引 proxy（赋值即修补） |
| `tracer.invoke(prompt)` | 在 trace 中添加 prompt |
| `model.generate(...)` | 带干预的生成 |
| `model.output` | 最终模型输出 logits |
| `model._model` | 底层 HuggingFace 模型 |

## 与其他工具的比较

| 特性 | nnsight | TransformerLens | pyvene |
|---------|---------|-----------------|--------|
| 任意架构 | 是 | 仅 Transformers | 是 |
| 远程执行 | 是 (NDIF) | 否 | 否 |
| 一致的 API | 否 | 是 | 是 |
| 延迟执行 | 是 | 否 | 否 |
| HuggingFace 原生 | 是 | 重新实现 | 是 |
| 可共享配置 | 否 | 否 | 是 |

## 参考文档

有关详细的 API 文档、教程和高级用法，请参阅 `references/` 文件夹：

| 文件 | 内容 |
|------|----------|
| [references/README.md](references/README.md) | 概述和快速入门指南 |
| [references/api.md](references/api.md) | LanguageModel、tracing、proxy 对象的完整 API 参考 |
| [references/tutorials.md](references/tutorials.md) | 本地和远程可解释性的分步教程 |

## 外部资源

### 教程
- [Getting Started](https://nnsight.net/start/)
- [Features Overview](https://nnsight.net/features/)
- [Remote Execution](https://nnsight.net/notebooks/features/remote_execution/)
- [Applied Tutorials](https://nnsight.net/applied_tutorials/)

### 官方文档
- [Official Docs](https://nnsight.net/documentation/)
- [NDIF Info](https://ndif.us/)
- [Community Forum](https://discuss.ndif.us/)

### 论文
- [NNsight and NDIF Paper](https://arxiv.org/abs/2407.14561) - Fiotto-Kaufman et al. (ICLR 2025)

## 架构支持

nnsight 适用于任何 PyTorch 模型:
- **Transformers**: GPT-2, LLaMA, Mistral 等
- **状态空间模型**: Mamba
- **视觉模型**: ViT, CLIP
- **自定义架构**: 任何 nn.Module

关键是要了解模块结构以访问正确的组件。
