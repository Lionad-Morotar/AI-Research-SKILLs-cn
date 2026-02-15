# nnsight API 参考

## LanguageModel

用于包装语言模型并提供干预能力的主类。

### 加载模型

```python
from nnsight import LanguageModel

# 基本加载
model = LanguageModel("openai-community/gpt2", device_map="auto")

# 更大的模型
model = LanguageModel("meta-llama/Llama-3.1-8B", device_map="auto")

# 使用自定义分词器设置
model = LanguageModel(
    "gpt2",
    device_map="auto",
    torch_dtype=torch.float16,
)
```

### 模型属性

```python
# 访问底层 HuggingFace 模型
model._model

# 访问分词器
model.tokenizer

# 模型配置
model._model.config
```

---

## 追踪上下文

`trace()` 方法创建一个延迟执行的上下文。

### 基本追踪

```python
with model.trace("Hello world") as tracer:
    # 操作被记录，但不会立即执行
    hidden = model.transformer.h[5].output[0].save()
    logits = model.output.save()

# 上下文结束后，操作执行，保存的值可用
print(hidden.shape)
```

### 追踪参数

```python
with model.trace(
    prompt,                    # 输入文本或词元
    remote=False,              # 使用 NDIF 远程执行
    validate=True,             # 验证张量形状
    scan=True,                 # 扫描形状信息
) as tracer:
    ...
```

### 远程执行

```python
# 相同的代码可以远程运行
with model.trace("Hello", remote=True) as tracer:
    hidden = model.transformer.h[5].output[0].save()
```

---

## 代理对象

在追踪上下文内部，访问模块会返回代理（Proxy）对象。

### 访问值

```python
with model.trace("Hello") as tracer:
    # 这些都是代理对象
    layer_output = model.transformer.h[5].output[0]
    attention = model.transformer.h[5].attn.output

    # 操作会创建新的代理
    mean = layer_output.mean(dim=-1)
    normed = layer_output / layer_output.norm()
```

### 保存值

```python
with model.trace("Hello") as tracer:
    # 必须调用 .save() 才能在上下文外访问
    hidden = model.transformer.h[5].output[0].save()

# 现在 hidden 包含实际的张量
print(hidden.shape)
```

### 修改值

```python
with model.trace("Hello") as tracer:
    # 原地修改
    model.transformer.h[5].output[0][:] = 0

    # 用计算值替换
    model.transformer.h[5].output[0][:] = some_tensor

    # 算术修改
    model.transformer.h[5].output[0][:] *= 0.5
    model.transformer.h[5].output[0][:] += steering_vector
```

### 代理操作

```python
with model.trace("Hello") as tracer:
    h = model.transformer.h[5].output[0]

    # 索引
    first_token = h[:, 0, :]
    last_token = h[:, -1, :]

    # PyTorch 操作
    mean = h.mean(dim=-1)
    norm = h.norm()
    transposed = h.transpose(1, 2)

    # 保存结果
    mean.save()
```

---

## 模块访问模式

### GPT-2 结构

```python
with model.trace("Hello") as tracer:
    # 词嵌入
    embed = model.transformer.wte.output.save()
    pos_embed = model.transformer.wpe.output.save()

    # 层输出
    layer_out = model.transformer.h[5].output[0].save()

    # 注意力
    attn_out = model.transformer.h[5].attn.output.save()

    # MLP
    mlp_out = model.transformer.h[5].mlp.output.save()

    # 最终输出
    logits = model.output.save()
```

### LLaMA 结构

```python
with model.trace("Hello") as tracer:
    # 词嵌入
    embed = model.model.embed_tokens.output.save()

    # 层输出
    layer_out = model.model.layers[10].output[0].save()

    # 注意力
    attn_out = model.model.layers[10].self_attn.output.save()

    # MLP
    mlp_out = model.model.layers[10].mlp.output.save()

    # 最终输出
    logits = model.output.save()
```

### 查找模块名称

```python
# 打印模型结构
print(model._model)

# 或遍历
for name, module in model._model.named_modules():
    print(name)
```

---

## 多提示词（invoke）

在单个追踪中处理多个提示词。

### 基本用法

```python
with model.trace() as tracer:
    with tracer.invoke("First prompt"):
        hidden1 = model.transformer.h[5].output[0].save()

    with tracer.invoke("Second prompt"):
        hidden2 = model.transformer.h[5].output[0].save()
```

### 跨提示词干预

```python
with model.trace() as tracer:
    # 从第一个提示词获取激活
    with tracer.invoke("The cat sat on the"):
        cat_hidden = model.transformer.h[6].output[0].save()

    # 注入到第二个提示词
    with tracer.invoke("The dog ran through the"):
        model.transformer.h[6].output[0][:] = cat_hidden
        output = model.output.save()
```

---

## 生成

带干预的文本生成。

### 基本生成

```python
with model.trace() as tracer:
    with tracer.invoke("Once upon a time"):
        # 生成过程中的干预
        model.transformer.h[5].output[0][:] *= 1.2

    output = model.generate(max_new_tokens=50)

print(model.tokenizer.decode(output[0]))
```

---

## 梯度

访问梯度进行分析（不支持远程/vLLM）。

```python
with model.trace("The quick brown fox") as tracer:
    hidden = model.transformer.h[5].output[0].save()
    hidden.retain_grad()

    logits = model.output
    target_token = model.tokenizer.encode(" jumps")[0]
    loss = -logits[0, -1, target_token]
    loss.backward()

# 访问梯度
grad = hidden.grad
```

---

## NDIF 远程执行

### 设置

```python
import os
os.environ["NDIF_API_KEY"] = "your_key"

# 或直接配置
from nnsight import CONFIG
CONFIG.set_default_api_key("your_key")
```

### 使用远程

```python
model = LanguageModel("meta-llama/Llama-3.1-70B")

with model.trace("Hello", remote=True) as tracer:
    hidden = model.model.layers[40].output[0].save()
    logits = model.output.save()

# 结果从 NDIF 返回
print(hidden.shape)
```

### 会话（批处理请求）

```python
with model.session(remote=True) as session:
    with model.trace("First prompt"):
        h1 = model.model.layers[20].output[0].save()

    with model.trace("Second prompt"):
        h2 = model.model.layers[20].output[0].save()

# 两者在单个 NDIF 请求中运行
```

---

## 工具方法

### 提前停止

```python
with model.trace("Hello") as tracer:
    hidden = model.transformer.h[5].output[0].save()
    tracer.stop()  # 不运行剩余的层
```

### 验证

```python
# 执行前验证形状
with model.trace("Hello", validate=True) as tracer:
    hidden = model.transformer.h[5].output[0].save()
```

### 模块访问结果

```python
with model.trace("Hello") as tracer:
    # 访问方法调用的结果
    result = tracer.result
```

---

## 常见模块路径

| 模型 | 词嵌入 | 层 | 注意力 | MLP |
|-------|------------|--------|-----------|-----|
| GPT-2 | `transformer.wte` | `transformer.h[i]` | `transformer.h[i].attn` | `transformer.h[i].mlp` |
| LLaMA | `model.embed_tokens` | `model.layers[i]` | `model.layers[i].self_attn` | `model.layers[i].mlp` |
| Mistral | `model.embed_tokens` | `model.layers[i]` | `model.layers[i].self_attn` | `model.layers[i].mlp` |
