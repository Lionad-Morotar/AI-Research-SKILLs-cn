# 模型合并示例

来自 HuggingFace 成功模型和研究论文的真实世界合并配置。

## 目录
- 成功合并
- 基于 Mixtral 的合并
- 基于 Llama 的合并
- 任务特定合并
- 生产示例

## 成功合并

### Marcoro14-7B-slerp

**成就**：Open LLM Leaderboard #1（2024 年 2 月）
**方法**：SLERP
**来源**：HuggingFace

```yaml
# marcoro14-7b-slerp.yml
merge_method: slerp
slices:
  - sources:
      - model: AIDC-ai-business/Marcoroni-7B-v3
        layer_range: [0, 32]
      - model: EmbeddedLLM/Mistral-7B-Merge-14-v0.1
        layer_range: [0, 32]
parameters:
  t: 0.5  # 均等混合
dtype: bfloat16
```

**结果**：
- Open LLM Leaderboard 平均分：74.32
- 所有任务表现强劲
- 平滑的能力组合

### goliath-120b（Mixtral MoE）

**方法**：线性 + SLERP
**成就**：顶级 120B 模型

```yaml
# goliath-120b.yml
merge_method: slerp
slices:
  - sources:
      - model: alpindale/c4ai-command-r-plus-GPTQ
        layer_range: [0, 40]
      - model: CohereForAI/c4ai-command-r-v01
        layer_range: [0, 40]
parameters:
  t:
    - filter: self_attn
      value: [0, 0.5, 0.3, 0.7, 1]  # 层特定混合
    - filter: mlp
      value: [1, 0.5, 0.7, 0.3, 0]
    - value: 0.5  # 默认
dtype: float16
```

## 基于 Mixtral 的合并

### 数学 + 代码专家

**目标**：结合数学推理与代码生成

```yaml
# math-code-mixtral.yml
merge_method: task_arithmetic
base_model: mistralai/Mixtral-8x7B-v0.1
models:
  - model: WizardLM/WizardMath-7B-V1.1
    parameters:
      weight: 0.6  # 强调数学
  - model: ajibawa-2023/Code-Mixtral-8x7B
    parameters:
      weight: 0.4  # 添加代码
dtype: bfloat16
```

**期望能力**：
- 强数学推理
- 代码生成和理解
- 技术问题解决

### 聊天 + 角色扮演合并

```yaml
# chat-roleplay.yml
merge_method: slerp
slices:
  - sources:
      - model: teknium/OpenHermes-2.5-Mistral-7B
        layer_range: [0, 32]
      - model: Undi95/MLewd-ReMM-L2-Chat-20B-Part1
        layer_range: [0, 32]
parameters:
  t: 0.5
dtype: bfloat16
```

### 多任务 TIES 合并

```yaml
# multi-task-mixtral.yml
merge_method: ties
base_model: mistralai/Mixtral-8x7B-v0.1
models:
  - model: WizardLM/WizardMath-7B-V1.1
    parameters:
      density: 0.5
      weight: 1.0
  - model: teknium/OpenHermes-2.5-Mistral-7B
    parameters:
      density: 0.5
      weight: 1.0
  - model: ajibawa-2023/Code-Mixtral-8x7B
    parameters:
      density: 0.5
      weight: 1.0
parameters:
  normalize: true
dtype: bfloat16
```

## 基于 Llama 的合并

### Platypus-Hermes 合并

**模型**：Garage-bAInd/Platypus2-13B + WizardLM/WizardLM-13B-V1.2

```yaml
# platypus-hermes-13b.yml
merge_method: linear
models:
  - model: garage-bAInd/Platypus2-13B
    parameters:
      weight: 0.5
  - model: WizardLM/WizardLM-13B-V1.2
    parameters:
      weight: 0.3
  - model: psmathur/orca_mini_v3_13b
    parameters:
      weight: 0.2
dtype: float16
```

### DARE-TIES Llama 合并

**来源**：DARE 论文（arXiv 2311.03099）

```yaml
# dare-ties-llama.yml
merge_method: dare_ties
base_model: meta-llama/Llama-2-7b-hf
models:
  - model: WizardLM/WizardLM-7B-V1.0
    parameters:
      density: 0.5   # 保留前 50%
      weight: 0.6
      dare:
        drop_rate: 0.9  # 丢弃 90% 的增量
  - model: garage-bAInd/Platypus-7B
    parameters:
      density: 0.5
      weight: 0.4
      dare:
        drop_rate: 0.9
parameters:
  int8_mask: true
dtype: bfloat16
```

## 任务特定合并

### 医疗领域

**目标**：创建医疗专家模型

```yaml
# medical-specialist.yml
merge_method: task_arithmetic
base_model: mistralai/Mistral-7B-v0.1
models:
  - model: medalpaca/medalpaca-7b
    parameters:
      weight: 0.7  # 强医疗知识
  - model: teknium/OpenHermes-2.5-Mistral-7B
    parameters:
      weight: 0.3  # 添加通用聊天能力
dtype: bfloat16
```

### 法律助手

```yaml
# legal-assistant.yml
merge_method: slerp
slices:
  - sources:
      - model: law-ai/legal-bert-7b
        layer_range: [0, 32]
      - model: teknium/OpenHermes-2.5-Mistral-7B
        layer_range: [0, 32]
parameters:
  t:
    - filter: self_attn
      value: 0.7  # 在注意力中强调法律模型
    - filter: mlp
      value: 0.3  # MLP 中更多通用聊天
    - value: 0.5
dtype: bfloat16
```

### 多语言合并

```yaml
# multilingual-merge.yml
merge_method: linear
models:
  - model: mistralai/Mistral-7B-v0.1
    parameters:
      weight: 0.4  # 英语
  - model: CohereForAI/aya-23-7B
    parameters:
      weight: 0.3  # 多语言
  - model: Qwen/Qwen3-7B
    parameters:
      weight: 0.3  # 亚洲语言
dtype: bfloat16
```

## 生产示例

### 渐进式合并（更安全）

**策略**：增量合并，每步测试

```yaml
# 步骤 1：合并两个模型
# step1.yml
merge_method: slerp
slices:
  - sources:
      - model: base_model
        layer_range: [0, 32]
      - model: specialist_1
        layer_range: [0, 32]
parameters:
  t: 0.3  # 保守混合
dtype: bfloat16
```

```yaml
# 步骤 2：将第三个模型添加到结果
# step2.yml
merge_method: slerp
slices:
  - sources:
      - model: ./merged_step1  # 上一次合并
        layer_range: [0, 32]
      - model: specialist_2
        layer_range: [0, 32]
parameters:
  t: 0.3  # 保守
dtype: bfloat16
```

**优点**：
- 每次合并后测试
- 更容易调试
- 质量下降时可停止

### A/B 测试设置

```yaml
# variant_a.yml - 保守
merge_method: slerp
slices:
  - sources:
      - model: base_model
        layer_range: [0, 32]
      - model: specialist
        layer_range: [0, 32]
parameters:
  t: 0.3  # 30% 专家
dtype: bfloat16
```

```yaml
# variant_b.yml - 激进
merge_method: slerp
slices:
  - sources:
      - model: base_model
        layer_range: [0, 32]
      - model: specialist
        layer_range: [0, 32]
parameters:
  t: 0.7  # 70% 专家
dtype: bfloat16
```

**测试两者**，选择表现最佳者

### Frankenmerge（实验性）

**警告**：实验性，可能不工作

```yaml
# frankenmerge.yml
merge_method: passthrough
slices:
  # 模型 A 的前 8 层
  - sources:
      - model: model_a
        layer_range: [0, 8]

  # 模型 B 的中间 16 层
  - sources:
      - model: model_b
        layer_range: [8, 24]

  # 模型 C 的最后 8 层
  - sources:
      - model: model_c
        layer_range: [24, 32]
dtype: bfloat16
```

**用例**：创建非标准层数的模型

### 从合并创建 MoE

```yaml
# moe-from-merges.yml
merge_method: moe
base_model: mistralai/Mistral-7B-v0.1
experts:
  - source_model: WizardLM/WizardMath-7B-V1.1
    positive_prompts:
      - "math"
      - "calculate"
      - "solve"
      - "equation"

  - source_model: ajibawa-2023/Code-Mistral-7B
    positive_prompts:
      - "code"
      - "python"
      - "function"
      - "programming"

  - source_model: teknium/OpenHermes-2.5-Mistral-7B
    positive_prompts:
      - "chat"
      - "conversation"
      - "help"
      - "question"
dtype: bfloat16
```

**结果**：基于提示词的动态专家选择

## 命令行示例

### 基础合并

```bash
# 简单的双模型 SLERP
mergekit-yaml config.yml ./output-model \
  --cuda \
  --lazy-unpickle
```

### 大模型合并（低显存）

```bash
# 在 CPU 上合并（慢但 8GB 显存可用）
mergekit-yaml config.yml ./output-model \
  --allow-crimes \  # 启用 CPU 卸载
  --low-cpu-memory
```

### 合并并上传

```bash
# 合并并推送到 HuggingFace
mergekit-yaml config.yml ./merged-model --cuda

cd merged-model
python << EOF
from transformers import AutoModel, AutoTokenizer

model = AutoModel.from_pretrained("./")
tokenizer = AutoTokenizer.from_pretrained("./")

model.push_to_hub("username/my-merged-model")
tokenizer.push_to_hub("username/my-merged-model")
EOF
```

### 批量合并

```bash
# 合并多个配置
for config in configs/*.yml; do
  output="./output/$(basename $config .yml)"
  mergekit-yaml $config $output --cuda
done
```

## 成功合并的技巧

1. **从保守开始**：SLERP 使用 t=0.3-0.5，测试后再提高
2. **匹配架构**：只合并相同基础架构的模型
3. **广泛测试**：部署前在多个任务上基准测试
4. **层特定合并**：注意力与 MLP 使用不同的 t 值通常效果更好
5. **合并 3+ 模型时使用 DARE**：DARE-TIES 通常最佳
6. **渐进式合并**：生产环境，增量合并并测试

## 资源

- **HuggingFace 模型**：浏览合并模型获取灵感
- **Open LLM Leaderboard**：查看顶级合并模型
- **mergekit 示例**：https://github.com/arcee-ai/mergekit/tree/main/examples
