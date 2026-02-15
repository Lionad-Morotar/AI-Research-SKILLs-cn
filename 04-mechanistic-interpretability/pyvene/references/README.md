# pyvene 参考文档

本目录包含 pyvene 的综合参考资料。

## 目录

- [api.md](api.md) - IntervenableModel、干预类型和配置的完整 API 参考
- [tutorials.md](tutorials.md) - 因果追踪、激活修补和可训练干预的分步教程

## 快速链接

- **官方文档**: https://stanfordnlp.github.io/pyvene/
- **GitHub 仓库**: https://github.com/stanfordnlp/pyvene
- **论文**: https://arxiv.org/abs/2403.07809 (NAACL 2024)

## 安装

```bash
pip install pyvene
```

## 基本用法

```python
import pyvene as pv
from transformers import AutoModelForCausalLM, AutoTokenizer

# 加载模型
model = AutoModelForCausalLM.from_pretrained("gpt2")
tokenizer = AutoTokenizer.from_pretrained("gpt2")

# 定义干预
config = pv.IntervenableConfig(
    representations=[
        pv.RepresentationConfig(
            layer=5,
            component="block_output",
            intervention_type=pv.VanillaIntervention,
        )
    ]
)

# 创建可干预模型
intervenable = pv.IntervenableModel(config, model)

# 运行干预（将激活从源交换到基准）
base_inputs = tokenizer("The cat sat on the", return_tensors="pt")
source_inputs = tokenizer("The dog ran through the", return_tensors="pt")

_, outputs = intervenable(
    base=base_inputs,
    sources=[source_inputs],
)
```

## 核心概念

### 干预类型
- **VanillaIntervention**: 在运行之间交换激活
- **AdditionIntervention**: 将源激活添加到基准激活
- **ZeroIntervention**: 将激活归零（消融）
- **CollectIntervention**: 收集激活但不修改
- **RotatedSpaceIntervention**: 用于因果发现的可训练干预

### 组件
定位模型的特定部分：
- `block_input`, `block_output`
- `mlp_input`, `mlp_output`, `mlp_activation`
- `attention_input`, `attention_output`
- `query_output`, `key_output`, `value_output`

### HuggingFace 集成
通过 HuggingFace Hub 保存和加载干预，以实现可复现性。
