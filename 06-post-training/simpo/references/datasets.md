# 数据集

SimPO 训练偏好数据集完整指南。

## 数据集格式

### 必填字段

偏好数据集必须包含：
```json
{
  "prompt": "用户问题或指令",
  "chosen": "更好/偏好的回复",
  "rejected": "较差/被拒绝的回复"
}
```

**替代字段名**（自动检测）：
- `prompt` → `question`, `instruction`, `input`
- `chosen` → `response_chosen`, `winner`, `preferred`
- `rejected` → `response_rejected`, `loser`

### 示例条目

```json
{
  "prompt": "用简单的语言解释量子计算。",
  "chosen": "量子计算使用量子比特（qubits），它可以通过叠加同时存在于多种状态。这使得量子计算机能够同时处理多种可能性，在密码学和优化等特定任务上可能比经典计算机快得多。",
  "rejected": "它就像普通计算，只是量子的。"
}
```

## 热门数据集

### 1. UltraFeedback（推荐）

**HuggingFaceH4/ultrafeedback_binarized**:
- **规模**：6 万个偏好对
- **质量**：高（GPT-4 标注）
- **领域**：通用指令遵循
- **格式**：干净，可直接使用

**配置**：
```yaml
dataset_mixer:
  HuggingFaceH4/ultrafeedback_binarized: 1.0
dataset_splits:
  - train_prefs
  - test_prefs
```

### 2. Argilla UltraFeedback（清洗版）

**argilla/ultrafeedback-binarized-preferences-cleaned**:
- **规模**：5 万对（已过滤）
- **质量**：非常高（去重、清洗）
- **领域**：通用
- **格式**：干净

**配置**：
```yaml
dataset_mixer:
  argilla/ultrafeedback-binarized-preferences-cleaned: 1.0
```

### 3. Distilabel Math

**argilla/distilabel-math-preference-dpo**:
- **规模**：3 万对
- **质量**：高（GSM8K、MATH）
- **领域**：数学推理
- **格式**：数学专用

**配置**：
```yaml
dataset_mixer:
  argilla/distilabel-math-preference-dpo: 1.0
```

### 4. HelpSteer

**nvidia/HelpSteer**:
- **规模**：3.8 万样本
- **质量**：高（人工评分）
- **领域**：有用性对齐
- **格式**：多属性评分

**配置**：
```yaml
dataset_mixer:
  nvidia/HelpSteer: 1.0
```

### 5. Anthropic HH-RLHF

**Anthropic/hh-rlhf**:
- **规模**：16.1 万样本
- **质量**：高（人工偏好）
- **领域**：无害 + 有用
- **格式**：对话式

**配置**：
```yaml
dataset_mixer:
  Anthropic/hh-rlhf: 1.0
```

## 数据集混合

### 多数据集组合

**等比例混合**：
```yaml
dataset_mixer:
  HuggingFaceH4/ultrafeedback_binarized: 0.5
  Anthropic/hh-rlhf: 0.5
```

**加权混合**：
```yaml
dataset_mixer:
  HuggingFaceH4/ultrafeedback_binarized: 0.7
  argilla/distilabel-math-preference-dpo: 0.2
  nvidia/HelpSteer: 0.1
```

**领域特定侧重**：
```yaml
# 80% 通用 + 20% 数学
dataset_mixer:
  HuggingFaceH4/ultrafeedback_binarized: 0.8
  argilla/distilabel-math-preference-dpo: 0.2
```

## 数据质量

### 质量指标

**好的偏好数据**：
- ✅ chosen/rejected 之间有明显的质量差异
- ✅ 多样化的提示词
- ✅ 最少的噪声/标注错误
- ✅ 适当的难度级别

**差的偏好数据**：
- ❌ 偏好模棱两可
- ❌ 重复的提示词
- ❌ 标注噪声
- ❌ 过于简单/困难的提示词

### 质量过滤

**按长度差异过滤**：
```python
def filter_by_length(example):
    chosen_len = len(example['chosen'].split())
    rejected_len = len(example['rejected'].split())
    # 如果 chosen 明显较短则拒绝（可能是低质量）
    return chosen_len >= rejected_len * 0.5

dataset = dataset.filter(filter_by_length)
```

**按多样性过滤**：
```python
seen_prompts = set()

def filter_duplicates(example):
    prompt = example['prompt']
    if prompt in seen_prompts:
        return False
    seen_prompts.add(prompt)
    return True

dataset = dataset.filter(filter_duplicates)
```

## 自定义数据集创建

### 格式 1：JSON Lines

**文件**（`preferences.jsonl`）：
```jsonl
{"prompt": "什么是 Python？", "chosen": "Python 是一种高级编程语言...", "rejected": "它是一种蛇。"}
{"prompt": "解释 AI。", "chosen": "AI 指的是能够...", "rejected": "它是会思考的计算机。"}
```

**加载**：
```yaml
dataset_mixer:
  json:
    data_files: preferences.jsonl
```

### 格式 2：HuggingFace 数据集

**从字典创建**：
```python
from datasets import Dataset

data = {
    "prompt": ["什么是 Python？", "解释 AI。"],
    "chosen": ["Python 是...", "AI 指的是..."],
    "rejected": ["它是一种蛇。", "它是计算机..."]
}

dataset = Dataset.from_dict(data)
dataset.push_to_hub("username/my-preferences")
```

**在配置中使用**：
```yaml
dataset_mixer:
  username/my-preferences: 1.0
```

### 格式 3：ChatML

**用于对话数据**：
```json
{
  "prompt": [
    {"role": "user", "content": "什么是量子计算？"}
  ],
  "chosen": [
    {"role": "assistant", "content": "量子计算使用量子比特..."}
  ],
  "rejected": [
    {"role": "assistant", "content": "它就像普通计算，只是量子的。"}
  ]
}
```

**应用聊天模板**：
```yaml
dataset_text_field: null  # 将应用聊天模板
```

## 合成数据生成

### 使用 GPT-4

**提示词模板**：
```
Given the following question:
{prompt}

Generate two responses:
1. A high-quality, detailed response (chosen)
2. A low-quality, brief response (rejected)

Format as JSON with "chosen" and "rejected" fields.
```

**示例代码**：
```python
import openai

def generate_pair(prompt):
    response = openai.ChatCompletion.create(
        model="gpt-4",
        messages=[{
            "role": "user",
            "content": f"Given: {prompt}\n\nGenerate chosen/rejected pair in JSON."
        }]
    )
    return json.loads(response.choices[0].message.content)

# 生成数据集
prompts = load_prompts()
dataset = [generate_pair(p) for p in prompts]
```

### 使用本地模型

**使用 vLLM**：
```python
from vllm import LLM

llm = LLM(model="meta-llama/Meta-Llama-3-70B-Instruct")

def generate_variations(prompt):
    # 生成多个补全
    outputs = llm.generate(
        [prompt] * 4,
        sampling_params={
            "temperature": 0.8,
            "top_p": 0.9,
            "max_tokens": 512
        }
    )

    # 选择最好/最差
    chosen = max(outputs, key=lambda x: len(x.outputs[0].text))
    rejected = min(outputs, key=lambda x: len(x.outputs[0].text))

    return {
        "prompt": prompt,
        "chosen": chosen.outputs[0].text,
        "rejected": rejected.outputs[0].text
    }
```

## 数据预处理

### 截断

**限制序列长度**：
```yaml
max_prompt_length: 512
max_completion_length: 512
max_length: 1024  # 总计
```

**实现**：
```python
def truncate_example(example):
    tokenizer.truncation_side = "left"  # 对于提示词
    prompt_tokens = tokenizer(
        example['prompt'],
        max_length=512,
        truncation=True
    )

    tokenizer.truncation_side = "right"  # 对于补全
    chosen_tokens = tokenizer(
        example['chosen'],
        max_length=512,
        truncation=True
    )

    return {
        "prompt": tokenizer.decode(prompt_tokens['input_ids']),
        "chosen": tokenizer.decode(chosen_tokens['input_ids'])
    }

dataset = dataset.map(truncate_example)
```

### 去重

**移除完全重复**：
```python
dataset = dataset.unique('prompt')
```

**移除近似重复**（MinHash）：
```python
from datasketch import MinHash, MinHashLSH

def deduplicate_lsh(dataset, threshold=0.8):
    lsh = MinHashLSH(threshold=threshold, num_perm=128)
    seen = []

    for i, example in enumerate(dataset):
        m = MinHash(num_perm=128)
        for word in example['prompt'].split():
            m.update(word.encode('utf8'))

        if not lsh.query(m):
            lsh.insert(i, m)
            seen.append(example)

    return Dataset.from_list(seen)

dataset = deduplicate_lsh(dataset)
```

## 数据增强

### 提示词改写

```python
def paraphrase_prompt(example):
    # 使用改写模型
    paraphrased = paraphrase_model(example['prompt'])

    return [
        example,  # 原始
        {
            "prompt": paraphrased,
            "chosen": example['chosen'],
            "rejected": example['rejected']
        }
    ]

dataset = dataset.map(paraphrase_prompt, batched=False, remove_columns=[])
```

### 难度平衡

**混合简单/中等/困难**：
```python
def categorize_difficulty(example):
    prompt_len = len(example['prompt'].split())
    if prompt_len < 20:
        return "easy"
    elif prompt_len < 50:
        return "medium"
    else:
        return "hard"

dataset = dataset.map(lambda x: {"difficulty": categorize_difficulty(x)})

# 采样平衡数据集
easy = dataset.filter(lambda x: x['difficulty'] == 'easy').shuffle().select(range(1000))
medium = dataset.filter(lambda x: x['difficulty'] == 'medium').shuffle().select(range(1000))
hard = dataset.filter(lambda x: x['difficulty'] == 'hard').shuffle().select(range(1000))

balanced = concatenate_datasets([easy, medium, hard]).shuffle()
```

## 数据集统计

### 计算统计信息

```python
def compute_stats(dataset):
    prompt_lens = [len(x['prompt'].split()) for x in dataset]
    chosen_lens = [len(x['chosen'].split()) for x in dataset]
    rejected_lens = [len(x['rejected'].split()) for x in dataset]

    print(f"数据集大小: {len(dataset)}")
    print(f"平均提示词长度: {np.mean(prompt_lens):.1f} 词")
    print(f"平均 chosen 长度: {np.mean(chosen_lens):.1f} 词")
    print(f"平均 rejected 长度: {np.mean(rejected_lens):.1f} 词")
    print(f"Chosen > Rejected: {sum(c > r for c, r in zip(chosen_lens, rejected_lens)) / len(dataset):.1%}")

compute_stats(dataset)
```

**预期输出**：
```
数据集大小: 50000
平均提示词长度: 45.2 词
平均 chosen 长度: 180.5 词
平均 rejected 长度: 120.3 词
Chosen > Rejected: 85.2%
```

## 最佳实践

### 1. 质量优于数量

- **优先选择**：1 万对高质量配对
- **而非**：10 万对噪声配对

### 2. 清晰的偏好信号

- chosen 应该明显更好
- 避免边际差异
- 移除模棱两可的配对

### 3. 领域匹配

- 将数据集领域与目标用例匹配
- 混合数据集以获得更广泛的覆盖
- 包含安全过滤的数据

### 4. 训练前验证

```python
# 随机采样 10 个样本
samples = dataset.shuffle().select(range(10))

for ex in samples:
    print(f"提示词: {ex['prompt']}")
    print(f"Chosen: {ex['chosen'][:100]}...")
    print(f"Rejected: {ex['rejected'][:100]}...")
    print(f"偏好清晰: {'✓' if len(ex['chosen']) > len(ex['rejected']) else '?'}")
    print()
```

## 参考资料

- HuggingFace Datasets: https://huggingface.co/datasets
- Alignment Handbook: https://github.com/huggingface/alignment-handbook
- UltraFeedback: https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized
