# TransformerLens API 参考

## HookedTransformer

机制可解释性的核心类，在每个激活上包装带有钩子的 transformer 模型。

### 加载模型

```python
from transformer_lens import HookedTransformer

# 基础加载
model = HookedTransformer.from_pretrained("gpt2-small")

# 指定设备和数据类型
model = HookedTransformer.from_pretrained(
    "gpt2-medium",
    device="cuda",
    dtype=torch.float16
)

# 门控模型（LLaMA、Mistral）
import os
os.environ["HF_TOKEN"] = "your_token"
model = HookedTransformer.from_pretrained("meta-llama/Llama-2-7b-hf")
```

### from_pretrained() 参数

| 参数 | 类型 | 默认值 | 描述 |
|-----------|------|---------|-------------|
| `model_name` | str | 必填 | OFFICIAL_MODEL_NAMES 中的模型名称 |
| `fold_ln` | bool | True | 将 LayerNorm 权重折叠到后续层中 |
| `center_writing_weights` | bool | True | 居中残差流写入器均值 |
| `center_unembed` | bool | True | 居中去嵌入权重 |
| `dtype` | torch.dtype | None | 模型精度 |
| `device` | str | None | 目标设备 |
| `n_devices` | int | 1 | 模型并行的设备数量 |

### 权重矩阵

| 属性 | 形状 | 描述 |
|----------|-------|-------------|
| `W_E` | [d_vocab, d_model] | 词元嵌入矩阵 |
| `W_U` | [d_model, d_vocab] | 去嵌入矩阵 |
| `W_pos` | [n_ctx, d_model] | 位置嵌入 |
| `W_Q` | [n_layers, n_heads, d_model, d_head] | 查询权重 |
| `W_K` | [n_layers, n_heads, d_model, d_head] | 键权重 |
| `W_V` | [n_layers, n_heads, d_model, d_head] | 值权重 |
| `W_O` | [n_layers, n_heads, d_head, d_model] | 输出权重 |
| `W_in` | [n_layers, d_model, d_mlp] | MLP 输入权重 |
| `W_out` | [n_layers, d_mlp, d_model] | MLP 输出权重 |

### 核心方法

#### forward()

```python
logits = model(tokens)
logits = model(tokens, return_type="logits")
loss = model(tokens, return_type="loss")
logits, loss = model(tokens, return_type="both")
```

参数：
- `input`：词元张量或字符串
- `return_type`："logits"、"loss"、"both" 或 None
- `prepend_bos`：是否在开头添加 BOS 词元
- `start_at_layer`：从指定层开始执行
- `stop_at_layer`：在指定层停止执行

#### run_with_cache()

```python
logits, cache = model.run_with_cache(tokens)

# 选择性缓存（节省内存）
logits, cache = model.run_with_cache(
    tokens,
    names_filter=lambda name: "resid_post" in name
)

# 在 CPU 上缓存
logits, cache = model.run_with_cache(tokens, device="cpu")
```

#### run_with_hooks()

```python
def my_hook(activation, hook):
    # 修改激活
    activation[:, :, 0] = 0
    return activation

logits = model.run_with_hooks(
    tokens,
    fwd_hooks=[("blocks.5.hook_resid_post", my_hook)]
)
```

#### generate()

```python
output = model.generate(
    tokens,
    max_new_tokens=50,
    temperature=0.7,
    top_k=40,
    top_p=0.9,
    freq_penalty=1.0,
    use_past_kv_cache=True
)
```

### 分词方法

```python
# 字符串转词元
tokens = model.to_tokens("Hello world")  # [1, seq_len]
tokens = model.to_tokens("Hello", prepend_bos=False)

# 词元转字符串
text = model.to_string(tokens)

# 获取字符串词元（用于调试）
str_tokens = model.to_str_tokens("Hello world")
# ['', 'Hello', ' world']

# 单个词元验证
token_id = model.to_single_token(" Paris")  # 返回 int 或抛出错误
```

### 钩子管理

```python
# 清除所有钩子
model.reset_hooks()

# 添加永久钩子
model.add_hook("blocks.0.hook_resid_post", my_hook)

# 移除特定钩子
model.remove_hook("blocks.0.hook_resid_post")
```

---

## ActivationCache

存储并提供对前向传播中所有激活的访问。

### 访问激活

```python
logits, cache = model.run_with_cache(tokens)

# 按名称和层
residual = cache["resid_post", 5]
attention = cache["pattern", 3]
mlp_out = cache["mlp_out", 7]

# 完整名称字符串
residual = cache["blocks.5.hook_resid_post"]
```

### 缓存键

| 键模式 | 形状 | 描述 |
|-------------|-------|-------------|
| `hook_embed` | [batch, pos, d_model] | 词元嵌入 |
| `hook_pos_embed` | [batch, pos, d_model] | 位置嵌入 |
| `resid_pre, layer` | [batch, pos, d_model] | 注意力前的残差 |
| `resid_mid, layer` | [batch, pos, d_model] | 注意力后的残差 |
| `resid_post, layer` | [batch, pos, d_model] | MLP 后的残差 |
| `attn_out, layer` | [batch, pos, d_model] | 注意力输出 |
| `mlp_out, layer` | [batch, pos, d_model] | MLP 输出 |
| `pattern, layer` | [batch, head, q_pos, k_pos] | 注意力模式（softmax 后） |
| `attn_scores, layer` | [batch, head, q_pos, k_pos] | 注意力分数（softmax 前） |
| `q, layer` | [batch, pos, head, d_head] | 查询向量 |
| `k, layer` | [batch, pos, head, d_head] | 键向量 |
| `v, layer` | [batch, pos, head, d_head] | 值向量 |
| `z, layer` | [batch, pos, head, d_head] | 每个头的注意力输出 |

### 分析方法

#### decompose_resid()

将残差流分解为各组件的贡献：

```python
components, labels = cache.decompose_resid(
    layer=5,
    return_labels=True,
    mode="attn"  # 或 "mlp" 或 "full"
)
```

#### accumulated_resid()

获取每层的累积残差（用于 Logit Lens）：

```python
accumulated = cache.accumulated_resid(
    layer=None,  # 所有层
    incl_mid=False,
    apply_ln=True  # 应用最终 LayerNorm
)
```

#### logit_attrs()

计算组件的 logit 归因：

```python
attrs = cache.logit_attrs(
    residual_stack,
    tokens=target_tokens,
    incorrect_tokens=incorrect_tokens
)
```

#### stack_head_results()

堆叠注意力头输出：

```python
head_results = cache.stack_head_results(
    layer=-1,  # 所有层
    pos_slice=None  # 所有位置
)
# 形状：[n_layers, n_heads, batch, pos, d_model]
```

### 实用方法

```python
# 将缓存移动到设备
cache = cache.to("cpu")

# 移除批次维度（用于 batch_size=1）
cache = cache.remove_batch_dim()

# 获取所有键
keys = cache.keys()

# 迭代
for name, activation in cache.items():
    print(name, activation.shape)
```

---

## HookPoint

包装每个激活的基础钩子机制。

### 钩子函数签名

```python
def hook_fn(activation: torch.Tensor, hook: HookPoint) -> torch.Tensor:
    """
    参数：
        activation：当前激活值
        hook：HookPoint 对象（有 .name 属性）

    返回：
        修改后的激活（或 None 以保留原始值）
    """
    # 修改激活
    return activation
```

### 常见钩子模式

```python
# 零消融
def zero_hook(act, hook):
    act[:, :, :] = 0
    return act

# 均值消融
def mean_hook(act, hook):
    act[:, :, :] = act.mean(dim=0, keepdim=True)
    return act

# 从缓存中补丁
def patch_hook(act, hook):
    act[:, 5, :] = clean_cache[hook.name][:, 5, :]
    return act

# 添加引导向量
def steer_hook(act, hook):
    act += 0.5 * steering_vector
    return act
```

---

## 实用函数

### patching 模块

```python
from transformer_lens import patching

# 通用激活补丁
results = patching.generic_activation_patch(
    model=model,
    corrupted_tokens=corrupted,
    clean_cache=clean_cache,
    patching_metric=metric_fn,
    patch_setter=patch_fn,
    activation_name="resid_post",
    index_axis_names=("layer", "pos")
)
```

### FactoredMatrix

对分解权重矩阵的高效操作：

```python
from transformer_lens import FactoredMatrix

# QK 电路
QK = FactoredMatrix(model.W_Q[layer], model.W_K[layer].T)

# OV 电路
OV = FactoredMatrix(model.W_V[layer], model.W_O[layer])

# 获取完整矩阵
full = QK.AB

# SVD 分解
U, S, V = QK.svd()
```

---

## 配置

### HookedTransformerConfig

关键配置属性：

| 属性 | 描述 |
|-----------|-------------|
| `n_layers` | Transformer 层数 |
| `n_heads` | 注意力头数量 |
| `d_model` | 模型维度 |
| `d_head` | 头维度 |
| `d_mlp` | MLP 隐藏维度 |
| `d_vocab` | 词表大小 |
| `n_ctx` | 最大上下文长度 |
| `act_fn` | 激活函数名称 |
| `normalization_type` | "LN" 或 "LNPre" |

通过以下方式访问：
```python
model.cfg.n_layers
model.cfg.d_model
```
