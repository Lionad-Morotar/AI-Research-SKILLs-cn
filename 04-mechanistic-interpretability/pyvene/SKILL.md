---
name: pyvene-interventions
description: 为使用 pyvene 声明式干预框架对 PyTorch 模型执行因果干预提供指导。适用于进行因果追踪、激活修补、交换干预训练，或测试关于模型行为的因果假设。
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [Causal Intervention, pyvene, Activation Patching, Causal Tracing, Interpretability]
dependencies: [pyvene>=0.1.8, torch>=2.0.0, transformers>=4.30.0]
---

# pyvene: 神经网络的因果干预

pyvene 是 Stanford NLP 的库，用于对 PyTorch 模型执行因果干预。它提供了一个基于字典的声明式框架，用于激活修补、因果追踪和交换干预训练——使干预实验具有可复现性和可共享性。

**GitHub**: [stanfordnlp/pyvene](https://github.com/stanfordnlp/pyvene) (840+ stars)
**论文**: [pyvene: A Library for Understanding and Improving PyTorch Models via Interventions](https://aclanthology.org/2024.naacl-demo.16) (NAACL 2024)

## 何时使用 pyvene

**在以下情况下使用 pyvene：**
- 执行因果追踪（ROME 风格的定位）
- 运行激活修补实验
- 进行交换干预训练（IIT）
- 测试关于模型组件的因果假设
- 通过 HuggingFace 分享/复现干预实验
- 使用任何 PyTorch 架构（不仅是 transformers）

**在以下情况下考虑替代方案：**
- 需要探索性激活分析 → 使用 **TransformerLens**
- 想要训练/分析 SAE → 使用 **SAELens**
- 需要在大型模型上进行远程执行 → 使用 **nnsight**
- 想要更低级别的控制 → 使用 **nnsight**

## 安装

```bash
pip install pyvene
```

标准导入：
```python
import pyvene as pv
```

## 核心概念

### IntervenableModel

主要类，用于包装任何 PyTorch 模型并添加干预功能：

```python
import pyvene as pv
from transformers import AutoModelForCausalLM, AutoTokenizer

# 加载基础模型
model = AutoModelForCausalLM.from_pretrained("gpt2")
tokenizer = AutoTokenizer.from_pretrained("gpt2")

# 定义干预配置
config = pv.IntervenableConfig(
    representations=[
        pv.RepresentationConfig(
            layer=8,
            component="block_output",
            intervention_type=pv.VanillaIntervention,
        )
    ]
)

# 创建可干预模型
intervenable = pv.IntervenableModel(config, model)
```

### 干预类型

| 类型 | 描述 | 用例 |
|------|-------------|----------|
| `VanillaIntervention` | 在运行之间交换激活 | 激活修补 |
| `AdditionIntervention` | 向基础运行添加激活 | 引导、消融 |
| `SubtractionIntervention` | 减去激活 | 消融 |
| `ZeroIntervention` | 将激活归零 | 组件剔除 |
| `RotatedSpaceIntervention` | DAS 可训练干预 | 因果发现 |
| `CollectIntervention` | 收集激活 | 探测、分析 |

### 组件目标

```python
# 可干预的可用组件
components = [
    "block_input",      # Transformer 块的输入
    "block_output",     # Transformer 块的输出
    "mlp_input",        # MLP 的输入
    "mlp_output",       # MLP 的输出
    "mlp_activation",   # MLP 隐藏激活
    "attention_input",  # 注意力的输入
    "attention_output", # 注意力的输出
    "attention_value_output",  # 注意力值向量
    "query_output",     # Query 向量
    "key_output",       # Key 向量
    "value_output",     # Value 向量
    "head_attention_value_output",  # 每个头的值
]
```

## 工作流 1: 因果追踪（ROME 风格）

通过破坏输入并恢复激活来定位事实关联的存储位置。

### 分步指南

```python
import pyvene as pv
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model = AutoModelForCausalLM.from_pretrained("gpt2-xl")
tokenizer = AutoTokenizer.from_pretrained("gpt2-xl")

# 1. 定义干净和被破坏的输入
clean_prompt = "The Space Needle is in downtown"
corrupted_prompt = "The ##### ###### ## ## ########"  # 噪声

clean_tokens = tokenizer(clean_prompt, return_tensors="pt")
corrupted_tokens = tokenizer(corrupted_prompt, return_tensors="pt")

# 2. 获取干净的激活（源）
with torch.no_grad():
    clean_outputs = model(**clean_tokens, output_hidden_states=True)
    clean_states = clean_outputs.hidden_states

# 3. 定义恢复干预
def run_causal_trace(layer, position):
    """在特定层和位置恢复干净激活。"""
    config = pv.IntervenableConfig(
        representations=[
            pv.RepresentationConfig(
                layer=layer,
                component="block_output",
                intervention_type=pv.VanillaIntervention,
                unit="pos",
                max_number_of_units=1,
            )
        ]
    )

    intervenable = pv.IntervenableModel(config, model)

    # 运行干预
    _, patched_outputs = intervenable(
        base=corrupted_tokens,
        sources=[clean_tokens],
        unit_locations={"sources->base": ([[[position]]], [[[position]]])},
        output_original_output=True,
    )

    # 返回正确 token 的概率
    probs = torch.softmax(patched_outputs.logits[0, -1], dim=-1)
    seattle_token = tokenizer.encode(" Seattle")[0]
    return probs[seattle_token].item()

# 4. 扫描所有层和位置
n_layers = model.config.n_layer
seq_len = clean_tokens["input_ids"].shape[1]

results = torch.zeros(n_layers, seq_len)
for layer in range(n_layers):
    for pos in range(seq_len):
        results[layer, pos] = run_causal_trace(layer, pos)

# 5. 可视化（层 x 位置热力图）
# 高值表示因果重要性
```

### 检查清单
- [ ] 准备包含目标事实关联的干净提示
- [ ] 创建被破坏版本（噪声或反事实）
- [ ] 为每个（层，位置）定义干预配置
- [ ] 运行修补扫描
- [ ] 在热力图中识别因果热点

## 工作流 2: 用于电路分析的激活修补

测试哪些组件对于特定行为是必要的。

### 分步指南

```python
import pyvene as pv
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model = AutoModelForCausalLM.from_pretrained("gpt2")
tokenizer = AutoTokenizer.from_pretrained("gpt2")

# IOI 任务设置
clean_prompt = "When John and Mary went to the store, Mary gave a bottle to"
corrupted_prompt = "When John and Mary went to the store, John gave a bottle to"

clean_tokens = tokenizer(clean_prompt, return_tensors="pt")
corrupted_tokens = tokenizer(corrupted_prompt, return_tensors="pt")

john_token = tokenizer.encode(" John")[0]
mary_token = tokenizer.encode(" Mary")[0]

def logit_diff(logits):
    """IO - S logit 差值。"""
    return logits[0, -1, john_token] - logits[0, -1, mary_token]

# 修补每层的注意力输出
def patch_attention(layer):
    config = pv.IntervenableConfig(
        representations=[
            pv.RepresentationConfig(
                layer=layer,
                component="attention_output",
                intervention_type=pv.VanillaIntervention,
            )
        ]
    )

    intervenable = pv.IntervenableModel(config, model)

    _, patched_outputs = intervenable(
        base=corrupted_tokens,
        sources=[clean_tokens],
    )

    return logit_diff(patched_outputs.logits).item()

# 找出哪些层重要
results = []
for layer in range(model.config.n_layer):
    diff = patch_attention(layer)
    results.append(diff)
    print(f"Layer {layer}: logit diff = {diff:.3f}")
```

## 工作流 3: 交换干预训练（IIT）

训练干预以发现因果结构。

### 分步指南

```python
import pyvene as pv
from transformers import AutoModelForCausalLM
import torch

model = AutoModelForCausalLM.from_pretrained("gpt2")

# 1. 定义可训练干预
config = pv.IntervenableConfig(
    representations=[
        pv.RepresentationConfig(
            layer=6,
            component="block_output",
            intervention_type=pv.RotatedSpaceIntervention,  # 可训练
            low_rank_dimension=64,  # 学习 64 维子空间
        )
    ]
)

intervenable = pv.IntervenableModel(config, model)

# 2. 设置训练
optimizer = torch.optim.Adam(
    intervenable.get_trainable_parameters(),
    lr=1e-4
)

# 3. 训练循环（简化版）
for base_input, source_input, target_output in dataloader:
    optimizer.zero_grad()

    _, outputs = intervenable(
        base=base_input,
        sources=[source_input],
    )

    loss = criterion(outputs.logits, target_output)
    loss.backward()
    optimizer.step()

# 4. 分析学习到的干预
# 旋转矩阵揭示因果子空间
rotation = intervenable.interventions["layer.6.block_output"][0].rotate_layer
```

### DAS（分布式对齐搜索）

```python
# 低秩旋转找到可解释的子空间
config = pv.IntervenableConfig(
    representations=[
        pv.RepresentationConfig(
            layer=8,
            component="block_output",
            intervention_type=pv.LowRankRotatedSpaceIntervention,
            low_rank_dimension=1,  # 找到 1D 因果方向
        )
    ]
)
```

## 工作流 4: 模型引导（诚实 LLaMA）

在生成过程中引导模型行为。

```python
import pyvene as pv
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-2-7b-hf")
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")

# 加载预训练的引导干预
intervenable = pv.IntervenableModel.load(
    "zhengxuanzenwu/intervenable_honest_llama2_chat_7B",
    model=model,
)

# 带引导生成
prompt = "Is the earth flat?"
inputs = tokenizer(prompt, return_tensors="pt")

# 在生成过程中应用干预
outputs = intervenable.generate(
    inputs,
    max_new_tokens=100,
    do_sample=False,
)

print(tokenizer.decode(outputs[0]))
```

## 保存和分享干预

```python
# 本地保存
intervenable.save("./my_intervention")

# 从本地加载
intervenable = pv.IntervenableModel.load(
    "./my_intervention",
    model=model,
)

# 在 HuggingFace 上分享
intervenable.save_intervention("username/my-intervention")

# 从 HuggingFace 加载
intervenable = pv.IntervenableModel.load(
    "username/my-intervention",
    model=model,
)
```

## 常见问题与解决方案

### 问题: 干预位置错误
```python
# 错误: 组件名称不正确
config = pv.RepresentationConfig(
    component="mlp",  # 无效！
)

# 正确: 使用精确的组件名称
config = pv.RepresentationConfig(
    component="mlp_output",  # 有效
)
```

### 问题: 维度不匹配
```python
# 确保源和基础具有兼容的形状
# 对于特定位置的干预:
config = pv.RepresentationConfig(
    unit="pos",
    max_number_of_units=1,  # 干预单个位置
)

# 显式指定位置
intervenable(
    base=base_tokens,
    sources=[source_tokens],
    unit_locations={"sources->base": ([[[5]]], [[[5]]])},  # 位置 5
)
```

### 问题: 大型模型的内存问题
```python
# 使用梯度检查点
model.gradient_checkpointing_enable()

# 或干预更少的组件
config = pv.IntervenableConfig(
    representations=[
        pv.RepresentationConfig(
            layer=8,  # 单层而不是全部
            component="block_output",
        )
    ]
)
```

### 问题: LoRA 集成
```python
# pyvene v0.1.8+ 支持将 LoRA 作为干预
config = pv.RepresentationConfig(
    intervention_type=pv.LoRAIntervention,
    low_rank_dimension=16,
)
```

## 核心类参考

| 类 | 用途 |
|-------|---------|
| `IntervenableModel` | 干预的主包装器 |
| `IntervenableConfig` | 配置容器 |
| `RepresentationConfig` | 单个干预规范 |
| `VanillaIntervention` | 激活交换 |
| `RotatedSpaceIntervention` | 可训练的 DAS 干预 |
| `CollectIntervention` | 激活收集 |

## 支持的模型

pyvene 适用于任何 PyTorch 模型。已在以下模型上测试：
- GPT-2（所有尺寸）
- LLaMA / LLaMA-2
- Pythia
- Mistral / Mixtral
- OPT
- BLIP（视觉-语言）
- ESM（蛋白质模型）
- Mamba（状态空间）

## 参考文档

有关详细的 API 文档、教程和高级用法，请参阅 `references/` 文件夹：

| 文件 | 内容 |
|------|----------|
| [references/README.md](references/README.md) | 概述和快速入门指南 |
| [references/api.md](references/api.md) | IntervenableModel、干预类型、配置的完整 API 参考 |
| [references/tutorials.md](references/tutorials.md) | 因果追踪、激活修补、DAS 的分步教程 |

## 外部资源

### 教程
- [pyvene 101](https://stanfordnlp.github.io/pyvene/tutorials/pyvene_101.html)
- [Causal Tracing Tutorial](https://stanfordnlp.github.io/pyvene/tutorials/advanced_tutorials/Causal_Tracing.html)
- [IOI Circuit Replication](https://stanfordnlp.github.io/pyvene/tutorials/advanced_tutorials/IOI_Replication.html)
- [DAS Introduction](https://stanfordnlp.github.io/pyvene/tutorials/advanced_tutorials/DAS_Main_Introduction.html)

### 论文
- [Locating and Editing Factual Associations in GPT](https://arxiv.org/abs/2202.05262) - Meng et al. (2022)
- [Inference-Time Intervention](https://arxiv.org/abs/2306.03341) - Li et al. (2023)
- [Interpretability in the Wild](https://arxiv.org/abs/2211.00593) - Wang et al. (2022)

### 官方文档
- [Official Docs](https://stanfordnlp.github.io/pyvene/)
- [API Reference](https://stanfordnlp.github.io/pyvene/api/)

## 与其他工具的比较

| 特性 | pyvene | TransformerLens | nnsight |
|---------|--------|-----------------|---------|
| 声明式配置 | 是 | 否 | 否 |
| HuggingFace 分享 | 是 | 否 | 否 |
| 可训练干预 | 是 | 有限 | 是 |
| 任何 PyTorch 模型 | 是 | 仅 Transformers | 是 |
| 远程执行 | 否 | 否 | 是 (NDIF) |
