---
name: model-merging
description: 使用 mergekit 合并多个微调模型，无需重新训练即可组合能力。适用于通过融合特定领域专业知识（数学+编程+对话）、超越单一模型性能或快速实验模型变体来创建专业化模型。涵盖 SLERP、TIES-Merging、DARE、Task Arithmetic、线性合并以及生产部署策略。
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [Emerging Techniques, Model Merging, Mergekit, SLERP, TIES, DARE, Task Arithmetic, Model Fusion, No Retraining, Multi-Capability, Arcee AI]
dependencies: [mergekit, transformers, torch]
---

# 模型合并：组合预训练模型

## 何时使用此 Skill

当你需要以下场景时使用模型合并：
- **组合能力**：从多个微调模型中合并能力，无需重新训练
- **创建专业化模型**：通过融合特定领域专业知识（数学+编程+对话）
- **提升性能**：超越单一模型（基准测试通常提升 5-10%）
- **降低训练成本**：无需 GPU，合并可在 CPU 上运行
- **快速实验**：在几分钟而非几天内创建新模型变体
- **保留多种技能**：合并而不会发生灾难性遗忘

**成功案例**：Marcoro14-7B-slerp（2024年2月 Open LLM 掟行榜最佳），许多顶级 HuggingFace 模型都使用合并技术

**工具**：mergekit (Arcee AI)、LazyMergekit、Model Soup

## 安装

```bash
# 安装 mergekit
git clone https://github.com/arcee-ai/mergekit.git
cd mergekit
pip install -e .

# 或通过 pip 安装
pip install mergekit

# 可选：Transformer 库
pip install transformers torch
```

## 快速开始

### 简单线性合并

```yaml
# config.yml - 以相同权重合并两个模型
merge_method: linear
models:
  - model: mistralai/Mistral-7B-v0.1
    parameters:
      weight: 0.5
  - model: teknium/OpenHermes-2.5-Mistral-7B
    parameters:
      weight: 0.5
dtype: bfloat16
```

```bash
# 运行合并
mergekit-yaml config.yml ./merged-model --cuda

# 使用合并后的模型
python -m transformers.models.auto --model_name_or_path ./merged-model
```

### SLERP 合并（最适合 2 个模型）

```yaml
# config.yml - 球面插值
merge_method: slerp
slices:
  - sources:
      - model: mistralai/Mistral-7B-v0.1
        layer_range: [0, 32]
      - model: teknium/OpenHermes-2.5-Mistral-7B
        layer_range: [0, 32]
parameters:
  t: 0.5  # 插值因子（0=模型1，1=模型2）
dtype: bfloat16
```

## 核心概念

### 1. 合并方法

**线性（Model Soup）**
- 参数的简单加权平均
- 快速，适用于相似模型
- 可合并 2 个以上模型

```python
merged_weights = w1 * model1_weights + w2 * model2_weights + w3 * model3_weights
# 其中 w1 + w2 + w3 = 1
```

**SLERP（球面线性插值）**
- 在权重空间沿球面进行插值
- 保留权重向量的幅度
- 最适合合并 2 个模型
- 比线性更平滑

```python
# SLERP 公式
merged = (sin((1-t)*θ) / sin(θ)) * model1 + (sin(t*θ) / sin(θ)) * model2
# 其中 θ = arccos(dot(model1, model2))
# t ∈ [0, 1]
```

**Task Arithmetic（任务算术）**
- 提取"任务向量"（微调后 - 基础模型）
- 组合任务向量，添加到基础模型
- 适合合并多个专业化模型

```python
# 任务向量
task_vector = finetuned_model - base_model

# 合并多个任务向量
merged = base_model + α₁*task_vector₁ + α₂*task_vector₂
```

**TIES-Merging**
- 任务算术 + 稀疏化
- 解决参数中的符号冲突
- 最适合合并多个特定任务模型

**DARE（Drop And REscale）**
- 随机丢弃微调参数
- 重新缩放剩余参数
- 减少冗余，保持性能

### 2. 配置结构

```yaml
# 基本结构
merge_method: <method>  # linear, slerp, ties, dare_ties, task_arithmetic
base_model: <path>      # 可选：任务算术的基础模型

models:
  - model: <path/to/model1>
    parameters:
      weight: <float>   # 合并权重
      density: <float>  # 用于 TIES/DARE

  - model: <path/to/model2>
    parameters:
      weight: <float>

parameters:
  # 特定方法的参数

dtype: <dtype>  # bfloat16, float16, float32

# 可选
slices:  # 逐层合并
tokenizer:  # 分词器配置
```

## 合并方法指南

### 线性合并

**最适合**：简单模型组合，等权重

```yaml
merge_method: linear
models:
  - model: WizardLM/WizardMath-7B-V1.1
    parameters:
      weight: 0.4
  - model: teknium/OpenHermes-2.5-Mistral-7B
    parameters:
      weight: 0.3
  - model: NousResearch/Nous-Hermes-2-Mistral-7B-DPO
    parameters:
      weight: 0.3
dtype: bfloat16
```

### SLERP 合并

**最适合**：两个模型，平滑插值

```yaml
merge_method: slerp
slices:
  - sources:
      - model: mistralai/Mistral-7B-v0.1
        layer_range: [0, 32]
      - model: teknium/OpenHermes-2.5-Mistral-7B
        layer_range: [0, 32]
parameters:
  t: 0.5  # 0.0 = 第一个模型，1.0 = 第二个模型
dtype: bfloat16
```

**层级特定 SLERP：**

```yaml
merge_method: slerp
slices:
  - sources:
      - model: model_a
        layer_range: [0, 32]
      - model: model_b
        layer_range: [0, 32]
parameters:
  t:
    - filter: self_attn    # 注意力层
      value: 0.3
    - filter: mlp          # MLP 层
      value: 0.7
    - value: 0.5           # 其他层的默认值
dtype: bfloat16
```

### Task Arithmetic

**最适合**：组合专业技能

```yaml
merge_method: task_arithmetic
base_model: mistralai/Mistral-7B-v0.1
models:
  - model: WizardLM/WizardMath-7B-V1.1  # 数学
    parameters:
      weight: 0.5
  - model: teknium/OpenHermes-2.5-Mistral-7B  # 对话
    parameters:
      weight: 0.3
  - model: ajibawa-2023/Code-Mistral-7B  # 代码
    parameters:
      weight: 0.2
dtype: bfloat16
```

### TIES-Merging

**最适合**：多个模型，解决冲突

```yaml
merge_method: ties
base_model: mistralai/Mistral-7B-v0.1
models:
  - model: WizardLM/WizardMath-7B-V1.1
    parameters:
      density: 0.5  # 保留前 50% 的参数
      weight: 1.0
  - model: teknium/OpenHermes-2.5-Mistral-7B
    parameters:
      density: 0.5
      weight: 1.0
  - model: NousResearch/Nous-Hermes-2-Mistral-7B-DPO
    parameters:
      density: 0.5
      weight: 1.0
parameters:
  normalize: true
dtype: bfloat16
```

### DARE 合并

**最适合**：减少冗余

```yaml
merge_method: dare_ties
base_model: mistralai/Mistral-7B-v0.1
models:
  - model: WizardLM/WizardMath-7B-V1.1
    parameters:
      density: 0.5    # 丢弃 50% 的增量
      weight: 0.6
  - model: teknium/OpenHermes-2.5-Mistral-7B
    parameters:
      density: 0.5
      weight: 0.4
parameters:
  int8_mask: true  # 使用 int8 掩码（节省内存）
dtype: bfloat16
```

## 高级模式

### 逐层合并

```yaml
# 不同层使用不同模型
merge_method: passthrough
slices:
  - sources:
      - model: mistralai/Mistral-7B-v0.1
        layer_range: [0, 16]   # 前半部分
  - sources:
      - model: teknium/OpenHermes-2.5-Mistral-7B
        layer_range: [16, 32]  # 后半部分
dtype: bfloat16
```

### 从合并模型创建 MoE

```yaml
# 创建混合专家模型
merge_method: moe
base_model: mistralai/Mistral-7B-v0.1
experts:
  - source_model: WizardLM/WizardMath-7B-V1.1
    positive_prompts:
      - "math"
      - "calculate"
  - source_model: teknium/OpenHermes-2.5-Mistral-7B
    positive_prompts:
      - "chat"
      - "conversation"
  - source_model: ajibawa-2023/Code-Mistral-7B
    positive_prompts:
      - "code"
      - "python"
dtype: bfloat16
```

### 分词器合并

```yaml
merge_method: linear
models:
  - model: mistralai/Mistral-7B-v0.1
  - model: custom/specialized-model

tokenizer:
  source: "union"  # 组合两个模型的词表
  tokens:
    <|special_token|>:
      source: "custom/specialized-model"
```

## 最佳实践

### 1. 模型兼容性

```python
# ✅ 好：相同架构
models = [
    "mistralai/Mistral-7B-v0.1",
    "teknium/OpenHermes-2.5-Mistral-7B",  # 都是 Mistral 7B
]

# ❌ 差：不同架构
models = [
    "meta-llama/Llama-2-7b-hf",  # Llama
    "mistralai/Mistral-7B-v0.1",  # Mistral（不兼容！）
]
```

### 2. 权重选择

```yaml
# ✅ 好：权重总和为 1.0
models:
  - model: model_a
    parameters:
      weight: 0.6
  - model: model_b
    parameters:
      weight: 0.4  # 0.6 + 0.4 = 1.0

# ⚠️ 可接受：权重总和不等于 1（用于任务算术）
models:
  - model: model_a
    parameters:
      weight: 0.8
  - model: model_b
    parameters:
      weight: 0.8  # 可能提升性能
```

### 3. 方法选择

```python
# 根据使用场景选择合并方法：

# 2 个模型，平滑混合 → SLERP
merge_method = "slerp"

# 3 个以上模型，简单平均 → 线性
merge_method = "linear"

# 多个特定任务模型 → Task Arithmetic 或 TIES
merge_method = "ties"

# 想要减少冗余 → DARE
merge_method = "dare_ties"
```

### 4. 密度调优（TIES/DARE）

```yaml
# 保守开始（保留更多参数）
parameters:
  density: 0.8  # 保留 80%

# 如果性能良好，增加稀疏性
parameters:
  density: 0.5  # 保留 50%

# 如果性能下降，减少稀疏性
parameters:
  density: 0.9  # 保留 90%
```

### 5. 层级特定合并

```yaml
# 保留基础模型的开始和结束层
merge_method: passthrough
slices:
  - sources:
      - model: base_model
        layer_range: [0, 2]     # 保留前几层
  - sources:
      - model: merged_middle    # 合并中间层
        layer_range: [2, 30]
  - sources:
      - model: base_model
        layer_range: [30, 32]   # 保留最后几层
```

## 评估与测试

### 对合并模型进行基准测试

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

# 加载合并后的模型
model = AutoModelForCausalLM.from_pretrained("./merged-model")
tokenizer = AutoTokenizer.from_pretrained("./merged-model")

# 在各种任务上测试
test_prompts = {
    "math": "Calculate: 25 * 17 =",
    "code": "Write a Python function to reverse a string:",
    "chat": "What is the capital of France?",
}

for task, prompt in test_prompts.items():
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(**inputs, max_length=100)
    print(f"{task}: {tokenizer.decode(outputs[0])}")
```

### 常用基准测试

- **Open LLM Leaderboard**：通用能力
- **MT-Bench**：多轮对话
- **MMLU**：多任务准确性
- **HumanEval**：代码生成
- **GSM8K**：数学推理

## 生产部署

### 保存和上传

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

# 加载合并后的模型
model = AutoModelForCausalLM.from_pretrained("./merged-model")
tokenizer = AutoTokenizer.from_pretrained("./merged-model")

# 上传到 HuggingFace Hub
model.push_to_hub("username/my-merged-model")
tokenizer.push_to_hub("username/my-merged-model")
```

### 量化合并模型

```bash
# 使用 GGUF 量化
python convert.py ./merged-model --outtype f16 --outfile merged-model.gguf

# 使用 GPTQ 量化
python quantize_gptq.py ./merged-model --bits 4 --group_size 128
```

## 常见陷阱

### ❌ 陷阱 1：合并不兼容的模型

```yaml
# 错误：不同架构
models:
  - model: meta-llama/Llama-2-7b  # Llama 架构
  - model: mistralai/Mistral-7B   # Mistral 架构
```

**解决方法**：只合并相同架构的模型

### ❌ 陷阱 2：过度加权某个模型

```yaml
# 次优：一个模型占主导
models:
  - model: model_a
    parameters:
      weight: 0.95  # 太高
  - model: model_b
    parameters:
      weight: 0.05  # 太低
```

**解决方法**：使用更平衡的权重（0.3-0.7 范围）

### ❌ 陷阱 3：不进行评估

```bash
# 错误：合并后不测试就部署
mergekit-yaml config.yml ./merged-model
# 立即部署（有风险！）
```

**解决方法**：部署前始终进行基准测试

## 资源

- **mergekit GitHub**: https://github.com/arcee-ai/mergekit
- **HuggingFace 教程**: https://huggingface.co/blog/mlabonne/merge-models
- **LazyMergekit**: 自动合并笔记本
- **TIES 论文**: https://arxiv.org/abs/2306.01708
- **DARE 论文**: https://arxiv.org/abs/2311.03099

## 另见

- `references/methods.md` - 深入了解合并算法
- `references/examples.md` - 真实世界的合并配置
- `references/evaluation.md` - 基准测试和测试策略

