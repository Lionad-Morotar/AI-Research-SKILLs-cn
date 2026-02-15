# nnsight 教程

## 教程 1：基础激活分析

### 目标
加载模型，访问内部激活，并进行分析。

### 分步指南

```python
from nnsight import LanguageModel
import torch

# 1. 加载模型
model = LanguageModel("openai-community/gpt2", device_map="auto")

# 2. 追踪并收集激活
prompt = "The capital of France is"

with model.trace(prompt) as tracer:
    # 从多个层收集激活
    activations = {}
    for i in range(12):  # GPT-2 有 12 层
        activations[i] = model.transformer.h[i].output[0].save()

    # 获取最终的 logits
    logits = model.output.save()

# 3. 分析（在上下文外部）
print("各层激活范数:")
for layer, act in activations.items():
    print(f"  Layer {layer}: {act.norm().item():.2f}")

# 4. 检查预测结果
probs = torch.softmax(logits[0, -1], dim=-1)
top_tokens = probs.topk(5)
print("\n预测排名前五的 token:")
for token_id, prob in zip(top_tokens.indices, top_tokens.values):
    token_str = model.tokenizer.decode(token_id)
    print(f"  {token_str!r}: {prob.item():.3f}")
```

---

## 教程 2：激活修补

### 目标
将一个提示词的激活修补到另一个提示词中，以测试因果关系。

### 分步指南

```python
from nnsight import LanguageModel
import torch

model = LanguageModel("gpt2", device_map="auto")

clean_prompt = "The Eiffel Tower is in the city of"
corrupted_prompt = "The Colosseum is in the city of"

# 1. 获取干净的激活
with model.trace(clean_prompt) as tracer:
    clean_hidden = model.transformer.h[8].output[0].save()
    clean_logits = model.output.save()

# 2. 定义度量指标
paris_token = model.tokenizer.encode(" Paris")[0]
rome_token = model.tokenizer.encode(" Rome")[0]

def logit_diff(logits):
    return (logits[0, -1, paris_token] - logits[0, -1, rome_token]).item()

print(f"干净 prompt 的 logit 差值: {logit_diff(clean_logits):.3f}")

# 3. 将干净激活修补到污染 prompt 中
with model.trace(corrupted_prompt) as tracer:
    # 用干净激活替换第 8 层输出
    model.transformer.h[8].output[0][:] = clean_hidden
    patched_logits = model.output.save()

print(f"修补后的 logit 差值: {logit_diff(patched_logits):.3f}")

# 4. 系统性修补扫描
results = torch.zeros(12)  # 12 层

for layer in range(12):
    # 获取该层的干净激活
    with model.trace(clean_prompt) as tracer:
        clean_act = model.transformer.h[layer].output[0].save()

    # 修补到污染 prompt 中
    with model.trace(corrupted_prompt) as tracer:
        model.transformer.h[layer].output[0][:] = clean_act
        logits = model.output.save()

    results[layer] = logit_diff(logits)
    print(f"第 {layer} 层: {results[layer]:.3f}")

print(f"\n最重要的层: {results.argmax().item()}")
```

---

## 教程 3：跨提示词激活共享

### 目标
在单个追踪中，在不同提示词之间传递激活。

### 分步指南

```python
from nnsight import LanguageModel

model = LanguageModel("gpt2", device_map="auto")

with model.trace() as tracer:
    # 第一个提示词 - 获取 "cat" 的表示
    with tracer.invoke("The cat sat on the mat"):
        cat_hidden = model.transformer.h[6].output[0].save()

    # 第二个提示词 - 将 "cat" 注入到 "dog" 中
    with tracer.invoke("The dog ran through the park"):
        # 用 cat 的激活替换
        model.transformer.h[6].output[0][:] = cat_hidden
        modified_logits = model.output.save()

# dog 提示词现在拥有了 cat 的内部表示
print(f"修改后的 logits 形状: {modified_logits.shape}")
```

---

## 教程 4：使用 NDIF 进行远程执行

### 目标
在大型模型（70B+）上运行相同的可解释性代码。

### 分步指南

```python
from nnsight import LanguageModel
import os

# 1. 设置 API 密钥
os.environ["NDIF_API_KEY"] = "your_key_here"

# 2. 加载大模型（远程运行）
model = LanguageModel("meta-llama/Llama-3.1-70B")

# 3. 相同的代码，只需 remote=True
prompt = "The meaning of life is"

with model.trace(prompt, remote=True) as tracer:
    # 访问 70B 模型的第 40 层！
    hidden = model.model.layers[40].output[0].save()
    logits = model.output.save()

# 4. 结果从 NDIF 返回
print(f"隐藏层形状: {hidden.shape}")
print(f"Logits 形状: {logits.shape}")

# 5. 检查预测结果
import torch
probs = torch.softmax(logits[0, -1], dim=-1)
top_tokens = probs.topk(5)
print("\nLlama-70B 预测排名前五的 token:")
for token_id, prob in zip(top_tokens.indices, top_tokens.values):
    print(f"  {model.tokenizer.decode(token_id)!r}: {prob.item():.3f}")
```

### 使用会话进行批处理

```python
# 在一个 NDIF 请求中运行多个实验
with model.session(remote=True) as session:
    with model.trace("What is 2+2?"):
        math_hidden = model.model.layers[30].output[0].save()

    with model.trace("The capital of France is"):
        fact_hidden = model.model.layers[30].output[0].save()

# 比较表示
similarity = torch.cosine_similarity(
    math_hidden.mean(dim=1),
    fact_hidden.mean(dim=1),
    dim=-1
)
print(f"相似度: {similarity.item():.3f}")
```

---

## 教程 5：通过激活加法进行引导

### 目标
添加引导向量来改变模型行为。

### 分步指南

```python
from nnsight import LanguageModel
import torch

model = LanguageModel("gpt2", device_map="auto")

# 1. 获取对比激活
with model.trace("I love this movie, it's wonderful") as tracer:
    positive_hidden = model.transformer.h[6].output[0].save()

with model.trace("I hate this movie, it's terrible") as tracer:
    negative_hidden = model.transformer.h[6].output[0].save()

# 2. 计算引导方向
steering_vector = positive_hidden.mean(dim=1) - negative_hidden.mean(dim=1)

# 3. 不使用引导生成
test_prompt = "This restaurant is"
with model.trace(test_prompt) as tracer:
    normal_logits = model.output.save()

# 4. 使用引导生成
with model.trace(test_prompt) as tracer:
    # 在第 6 层添加引导
    model.transformer.h[6].output[0][:] += 3.0 * steering_vector
    steered_logits = model.output.save()

# 5. 比较预测结果
def top_prediction(logits):
    token = logits[0, -1].argmax()
    return model.tokenizer.decode(token)

print(f"正常: {top_prediction(normal_logits)}")
print(f"引导后（正向）: {top_prediction(steered_logits)}")
```

---

## 教程 6：Logit Lens

### 目标
查看模型在每一层的"信念"。

### 分步指南

```python
from nnsight import LanguageModel
import torch

model = LanguageModel("gpt2", device_map="auto")

prompt = "The quick brown fox jumps over the lazy"

with model.trace(prompt) as tracer:
    # 收集每层的残差流
    residuals = []
    for i in range(12):
        resid = model.transformer.h[i].output[0].save()
        residuals.append(resid)

# 访问模型的去嵌入层和最终 LayerNorm
W_U = model._model.lm_head.weight.T  # [d_model, vocab]
ln_f = model._model.transformer.ln_f

print("各层对最后一个 token 的预测:")
for i, resid in enumerate(residuals):
    # 应用最终 LayerNorm
    normed = ln_f(resid)

    # 投影到词表
    layer_logits = normed @ W_U

    # 获取预测
    probs = torch.softmax(layer_logits[0, -1], dim=-1)
    top_token = probs.argmax()
    top_prob = probs[top_token].item()

    print(f"第 {i} 层: {model.tokenizer.decode(top_token)!r} ({top_prob:.3f})")
```

---

## 外部资源

### 官方资源
- [入门指南](https://nnsight.net/start/)
- [功能概览](https://nnsight.net/features/)
- [文档](https://nnsight.net/documentation/)
- [教程](https://nnsight.net/tutorials/)

### NDIF 资源
- [NDIF 主页](https://ndif.us/)
- [可用模型](https://ndif.us/models)
- [API 密钥注册](https://login.ndif.us/)

### 论文
- [NNsight and NDIF](https://arxiv.org/abs/2407.14561) - ICLR 2025

### 社区
- [讨论论坛](https://discuss.ndif.us/)
- [GitHub Issues](https://github.com/ndif-team/nnsight/issues)
