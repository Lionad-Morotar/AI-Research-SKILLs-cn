# pyvene API 参考

## IntervenableModel

用于包装 PyTorch 模型进行干预的核心类。

### 基本用法

```python
import pyvene as pv
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("gpt2")

config = pv.IntervenableConfig(
    representations=[
        pv.RepresentationConfig(
            layer=5,
            component="block_output",
            intervention_type=pv.VanillaIntervention,
        )
    ]
)

intervenable = pv.IntervenableModel(config, model)
```

### 前向传播

```python
# 基本干预
original_output, intervened_output = intervenable(
    base=base_inputs,
    sources=[source_inputs],
)

# 使用单元位置（特定位置）
_, outputs = intervenable(
    base=base_inputs,
    sources=[source_inputs],
    unit_locations={"sources->base": ([[[5]]], [[[5]]])},  # 位置 5
)

# 同时返回原始输出
original, intervened = intervenable(
    base=base_inputs,
    sources=[source_inputs],
    output_original_output=True,
)
```

### 生成

```python
# 带干预的生成
outputs = intervenable.generate(
    base_inputs,
    sources=[source_inputs],
    max_new_tokens=50,
    do_sample=False,
)
```

### 保存与加载

```python
# 本地保存
intervenable.save("./my_intervention")

# 加载
intervenable = pv.IntervenableModel.load("./my_intervention", model=model)

# 保存到 HuggingFace
intervenable.save_intervention("username/my-intervention")

# 从 HuggingFace 加载
intervenable = pv.IntervenableModel.load(
    "username/my-intervention",
    model=model
)
```

### 获取可训练参数

```python
# 用于可训练干预
params = intervenable.get_trainable_parameters()
optimizer = torch.optim.Adam(params, lr=1e-4)
```

---

## IntervenableConfig

干预的配置容器。

### 基本配置

```python
config = pv.IntervenableConfig(
    representations=[
        pv.RepresentationConfig(...)
    ]
)
```

### 多重干预

```python
config = pv.IntervenableConfig(
    representations=[
        pv.RepresentationConfig(layer=3, component="block_output", ...),
        pv.RepresentationConfig(layer=5, component="mlp_output", ...),
        pv.RepresentationConfig(layer=7, component="attention_output", ...),
    ]
)
```

---

## RepresentationConfig

指定单个干预目标。

### 参数

| 参数 | 类型 | 描述 |
|-----------|------|-------------|
| `layer` | int | 层索引 |
| `component` | str | 要干预的组件 |
| `intervention_type` | type | 干预类 |
| `unit` | str | 干预单元（"pos"、"h" 等） |
| `max_number_of_units` | int | 最大干预单元数 |
| `low_rank_dimension` | int | 用于可训练干预 |
| `subspace_partition` | list | 维度范围 |

### 组件

| 组件 | 描述 |
|-----------|-------------|
| `block_input` | Transformer 块的输入 |
| `block_output` | Transformer 块的输出 |
| `mlp_input` | MLP 的输入 |
| `mlp_output` | MLP 的输出 |
| `mlp_activation` | MLP 隐藏层激活 |
| `attention_input` | 注意力的输入 |
| `attention_output` | 注意力的输出 |
| `attention_value_output` | 注意力值 |
| `query_output` | 查询向量 |
| `key_output` | 键向量 |
| `value_output` | 值向量 |
| `head_attention_value_output` | 每个头的值 |

### 配置示例

```python
# 特定位置干预
pv.RepresentationConfig(
    layer=5,
    component="block_output",
    intervention_type=pv.VanillaIntervention,
    unit="pos",
    max_number_of_units=1,
)

# 可训练低秩干预
pv.RepresentationConfig(
    layer=5,
    component="block_output",
    intervention_type=pv.LowRankRotatedSpaceIntervention,
    low_rank_dimension=64,
)

# 子空间干预
pv.RepresentationConfig(
    layer=5,
    component="block_output",
    intervention_type=pv.VanillaIntervention,
    subspace_partition=[[0, 256], [256, 512]],  # 前 512 维分割
)
```

---

## 干预类型

### 基本干预

#### VanillaIntervention
用源激活替换基础激活。

```python
pv.RepresentationConfig(
    intervention_type=pv.VanillaIntervention,
    ...
)
```

#### AdditionIntervention
将源激活添加到基础激活。

```python
pv.RepresentationConfig(
    intervention_type=pv.AdditionIntervention,
    ...
)
```

#### SubtractionIntervention
从基础激活中减去源激活。

```python
pv.RepresentationConfig(
    intervention_type=pv.SubtractionIntervention,
    ...
)
```

#### ZeroIntervention
将激活设置为零（消融）。

```python
pv.RepresentationConfig(
    intervention_type=pv.ZeroIntervention,
    ...
)
```

#### CollectIntervention
收集激活但不修改。

```python
config = pv.IntervenableConfig(
    representations=[
        pv.RepresentationConfig(
            layer=5,
            component="block_output",
            intervention_type=pv.CollectIntervention,
        )
    ]
)

intervenable = pv.IntervenableModel(config, model)
_, collected = intervenable(base=inputs)
# collected 包含激活
```

### 可训练干预

#### RotatedSpaceIntervention
满秩可训练旋转。

```python
pv.RepresentationConfig(
    intervention_type=pv.RotatedSpaceIntervention,
    ...
)
```

#### LowRankRotatedSpaceIntervention
低秩可训练干预（DAS）。

```python
pv.RepresentationConfig(
    intervention_type=pv.LowRankRotatedSpaceIntervention,
    low_rank_dimension=64,
    ...
)
```

#### BoundlessRotatedSpaceIntervention
无界 DAS 变体。

```python
pv.RepresentationConfig(
    intervention_type=pv.BoundlessRotatedSpaceIntervention,
    ...
)
```

#### SigmoidMaskIntervention
可学习的二值掩码。

```python
pv.RepresentationConfig(
    intervention_type=pv.SigmoidMaskIntervention,
    ...
)
```

---

## 单元位置

精确指定干预位置。

### 格式

```python
unit_locations = {
    "sources->base": (source_locations, base_locations)
}
```

### 示例

```python
# 单个位置
unit_locations = {"sources->base": ([[[5]]], [[[5]]])}

# 多个位置
unit_locations = {"sources->base": ([[[3, 5, 7]]], [[[3, 5, 7]]])}

# 不同的源和基础位置
unit_locations = {"sources->base": ([[[5]]], [[[10]]])}
```

---

## 支持的模型

pyvene 可与任何 PyTorch 模型配合使用。官方测试过的模型：

| 系列 | 模型 |
|--------|--------|
| GPT-2 | gpt2, gpt2-medium, gpt2-large, gpt2-xl |
| LLaMA | llama-7b, llama-2-7b, llama-2-13b |
| Pythia | pythia-70m 到 pythia-12b |
| Mistral | mistral-7b, mixtral-8x7b |
| Gemma | gemma-2b, gemma-7b |
| Vision | BLIP, LLaVA |
| 其他 | OPT, Phi, Qwen, ESM, Mamba |

---

## 快速参考：常用模式

### 激活补丁
```python
config = pv.IntervenableConfig(
    representations=[
        pv.RepresentationConfig(
            layer=layer,
            component="block_output",
            intervention_type=pv.VanillaIntervention,
        )
    ]
)
```

### 因果追踪（ROME 风格）
```python
config = pv.IntervenableConfig(
    representations=[
        # 首先用噪声破坏
        pv.RepresentationConfig(
            layer=0,
            component="block_input",
            intervention_type=pv.NoiseIntervention,
        ),
        # 然后在目标层恢复
        pv.RepresentationConfig(
            layer=target_layer,
            component="block_output",
            intervention_type=pv.VanillaIntervention,
        ),
    ]
)
```

### DAS（分布式对齐搜索）
```python
config = pv.IntervenableConfig(
    representations=[
        pv.RepresentationConfig(
            layer=layer,
            component="block_output",
            intervention_type=pv.LowRankRotatedSpaceIntervention,
            low_rank_dimension=1,  # 寻找 1D 因果方向
        )
    ]
)
```
