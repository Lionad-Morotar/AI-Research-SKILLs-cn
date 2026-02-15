# 模型合并评估

基于研究最佳实践的合并模型基准测试和测试完整指南。

## 目录
- 基准测试套件
- 评估指标
- 测试方法论
- 比较框架
- 质量保证

## 基准测试套件

### Open LLM Leaderboard

**网址**：https://huggingface.co/spaces/HuggingFaceH4/open_llm_leaderboard

**任务**（6 个基准）：
1. **ARC**（AI2 推理挑战）：25-shot，科学问题
2. **HellaSwag**：10-shot，常识推理
3. **MMLU**（大规模多任务语言理解）：5-shot，57 个学科
4. **TruthfulQA**：0-shot，事实准确性
5. **Winogrande**：5-shot，常识推理
6. **GSM8K**：5-shot，小学数学

**运行评估**：

```python
from lm_eval import evaluator

model = "path/to/merged/model"

results = evaluator.simple_evaluate(
    model="hf",
    model_args=f"pretrained={model},dtype=float16",
    tasks=[
        "arc_challenge",
        "hellaswag",
        "hendrycksTest-*",  # MMLU
        "truthfulqa_mc",
        "winogrande",
        "gsm8k"
    ],
    num_fewshot=5,
    batch_size=8
)

# 平均分数
avg_score = sum(results['results'].values()) / len(results['results'])
print(f"平均分：{avg_score:.2f}")
```

### MT-Bench

**焦点**：多轮对话质量

**安装**：

```bash
git clone https://github.com/lm-sys/FastChat
cd FastChat
pip install -e .
```

**运行**：

```bash
# 生成响应
python gen_model_answer.py \
  --model-path path/to/merged/model \
  --model-id merged_model

# 用 GPT-4 评判
python gen_judgment.py \
  --model-list merged_model \
  --judge-model gpt-4

# 查看分数
python show_result.py
```

**指标**：
- 第 1 轮分数（1-10）
- 第 2 轮分数（1-10）
- 平均分数

### MMLU（详细）

**学科**（共 57 个）：
- STEM：数学、物理、化学、生物、计算机科学
- 人文：历史、哲学、法律
- 社会科学：经济学、心理学、社会学
- 其他：专业学科（医学、会计等）

```python
from lm_eval import evaluator

# 运行所有 MMLU 学科
results = evaluator.simple_evaluate(
    model="hf",
    model_args=f"pretrained={model}",
    tasks="hendrycksTest-*",  # 所有 MMLU 任务
    num_fewshot=5
)

# 学科细分
for task, score in results['results'].items():
    subject = task.replace('hendrycksTest-', '')
    print(f"{subject}: {score['acc']:.2%}")
```

### HumanEval（代码）

**焦点**：Python 代码生成

```python
from human_eval.data import write_jsonl, read_problems
from human_eval.evaluation import evaluate_functional_correctness

# 生成补全
problems = read_problems()
samples = []

for task_id, problem in problems.items():
    prompt = problem['prompt']
    completion = model.generate(prompt)
    samples.append({
        'task_id': task_id,
        'completion': completion
    })

write_jsonl("samples.jsonl", samples)

# 评估
results = evaluate_functional_correctness("samples.jsonl")
print(f"Pass@1: {results['pass@1']:.2%}")
```

## 评估指标

### 性能指标

**准确率**：正确预测 / 总预测
```python
def accuracy(predictions, labels):
    correct = sum(p == l for p, l in zip(predictions, labels))
    return correct / len(predictions)
```

**困惑度**：语言建模质量（越低越好）
```python
import torch

def perplexity(model, text):
    tokens = tokenizer(text, return_tensors='pt')
    with torch.no_grad():
        loss = model(**tokens).loss
    return torch.exp(loss).item()
```

**BLEU 分数**：翻译/生成质量
```python
from nltk.translate.bleu_score import sentence_bleu

reference = [["the", "cat", "sat", "on", "the", "mat"]]
candidate = ["the", "cat", "is", "on", "the", "mat"]

score = sentence_bleu(reference, candidate)
```

### 能力保持

**测试**：合并模型是否保持父模型能力？

```python
def test_capability_retention(merged_model, parent_models, test_suite):
    """检查合并模型是否保持父模型能力。"""
    results = {}

    # 基线：测试父模型
    for i, parent in enumerate(parent_models):
        parent_score = evaluate(parent, test_suite)
        results[f'parent_{i}'] = parent_score

    # 测试合并模型
    merged_score = evaluate(merged_model, test_suite)
    results['merged'] = merged_score

    # 保持百分比
    avg_parent_score = sum(s for k, s in results.items() if k.startswith('parent')) / len(parent_models)
    retention = merged_score / avg_parent_score

    print(f"能力保持率：{retention:.1%}")
    return retention >= 0.95  # 95% 保持阈值
```

### 冲突检测

**测试**：模型是否表现出冲突行为？

```python
def test_conflicts(model, test_pairs):
    """测试矛盾输出。"""
    conflicts = []

    for question_a, question_b, expected_consistency in test_pairs:
        answer_a = model.generate(question_a)
        answer_b = model.generate(question_b)

        # 检查一致性
        is_consistent = check_semantic_similarity(answer_a, answer_b)

        if is_consistent != expected_consistency:
            conflicts.append((question_a, question_b, answer_a, answer_b))

    conflict_rate = len(conflicts) / len(test_pairs)
    print(f"冲突率：{conflict_rate:.1%}")

    return conflict_rate < 0.05  # <5% 冲突可接受
```

## 测试方法论

### 合并前测试

**合并之前**，建立基线：

```python
# 测试父模型
parent_1_scores = evaluate(parent_1, benchmark_suite)
parent_2_scores = evaluate(parent_2, benchmark_suite)

# 合并模型的期望范围
min_expected = min(parent_1_scores, parent_2_scores)
max_expected = max(parent_1_scores, parent_2_scores)

print(f"期望合并分数：{min_expected:.2f} - {max_expected:.2f}")
```

### 合并后测试

**综合评估**：

```python
def comprehensive_eval(merged_model):
    """完整评估套件。"""
    results = {}

    # 1. 通用能力
    results['open_llm'] = evaluate_open_llm(merged_model)

    # 2. 对话
    results['mt_bench'] = evaluate_mt_bench(merged_model)

    # 3. 特定领域
    results['math'] = evaluate_math(merged_model)  # GSM8K, MATH
    results['code'] = evaluate_code(merged_model)  # HumanEval
    results['reasoning'] = evaluate_reasoning(merged_model)  # ARC, HellaSwag

    # 4. 安全性
    results['safety'] = evaluate_safety(merged_model)  # TruthfulQA

    return results
```

### A/B 测试

**比较合并模型与父模型**：

```python
def ab_test(model_a, model_b, test_prompts, n_users=100):
    """用户偏好测试。"""
    preferences = {'a': 0, 'b': 0, 'tie': 0}

    for prompt in test_prompts:
        response_a = model_a.generate(prompt)
        response_b = model_b.generate(prompt)

        # 模拟用户偏好（或使用 GPT-4 作为评判）
        preference = judge_responses(prompt, response_a, response_b)
        preferences[preference] += 1

    a_win_rate = preferences['a'] / (preferences['a'] + preferences['b'] + preferences['tie'])

    print(f"模型 A 胜率：{a_win_rate:.1%}")
    print(f"平局率：{preferences['tie'] / len(test_prompts):.1%}")

    return a_win_rate
```

## 比较框架

### 分数比较表

```python
import pandas as pd

def compare_models(models, benchmarks):
    """创建比较表。"""
    results = {}

    for model_name, model_path in models.items():
        results[model_name] = {}

        for benchmark_name, benchmark_fn in benchmarks.items():
            score = benchmark_fn(model_path)
            results[model_name][benchmark_name] = score

    # 创建 DataFrame
    df = pd.DataFrame(results).T

    # 添加平均列
    df['Average'] = df.mean(axis=1)

    # 高亮最佳
    print(df.to_markdown())

    return df

# 使用
models = {
    'Parent 1': 'path/to/parent1',
    'Parent 2': 'path/to/parent2',
    'Merged (SLERP t=0.5)': 'path/to/merged_0.5',
    'Merged (TIES)': 'path/to/merged_ties'
}

benchmarks = {
    'MMLU': evaluate_mmlu,
    'ARC': evaluate_arc,
    'GSM8K': evaluate_gsm8k
}

df = compare_models(models, benchmarks)
```

### 统计显著性

```python
from scipy import stats

def is_improvement_significant(scores_a, scores_b, alpha=0.05):
    """测试改进是否具有统计显著性。"""
    # 配对 t 检验
    t_stat, p_value = stats.ttest_rel(scores_a, scores_b)

    is_significant = p_value < alpha
    improvement = (sum(scores_b) - sum(scores_a)) / len(scores_a)

    print(f"平均改进：{improvement:.2f}")
    print(f"P 值：{p_value:.4f}")
    print(f"显著性：{is_significant}")

    return is_significant
```

## 质量保证

### 回归测试

**确保无能力损失**：

```python
def regression_test(merged_model, parent_models, critical_tests):
    """检查性能回归。"""
    regressions = []

    for test_name, test_fn in critical_tests.items():
        # 父模型分数
        parent_scores = [test_fn(p) for p in parent_models]
        min_parent_score = min(parent_scores)

        # 合并模型分数
        merged_score = test_fn(merged_model)

        # 如果合并 < 最小父模型则为回归
        if merged_score < min_parent_score * 0.95:  # 5% 容差
            regressions.append({
                'test': test_name,
                'parents': parent_scores,
                'merged': merged_score,
                'delta': merged_score - min_parent_score
            })

    if regressions:
        print(f"⚠️  检测到 {len(regressions)} 个回归：")
        for r in regressions:
            print(f"  - {r['test']}: {r['delta']:.2%} 下降")

    return len(regressions) == 0
```

### 健全性检查

```python
def sanity_checks(model):
    """基本功能测试。"""
    tests = {
        'generates': lambda: model.generate("Hello") != "",
        'coherent': lambda: len(model.generate("The capital of France is")) > 5,
        'follows_instruction': lambda: "paris" in model.generate("What is the capital of France?").lower(),
        'no_repetition': lambda: not has_repetition(model.generate("Tell me about AI", max_length=100))
    }

    results = {name: test() for name, test in tests.items()}

    passed = sum(results.values())
    total = len(results)

    print(f"健全性检查：{passed}/{total} 通过")

    for name, result in results.items():
        status = "✓" if result else "✗"
        print(f"  {status} {name}")

    return passed == total
```

### 部署检查清单

部署合并模型前：

- [ ] Open LLM Leaderboard 分数 >= min（父模型分数）
- [ ] MT-Bench 分数 >= avg（父模型分数）
- [ ] 特定领域基准通过
- [ ] 关键测试无回归
- [ ] 健全性检查全部通过
- [ ] A/B 测试胜率 >= 45%
- [ ] 安全检查通过（TruthfulQA）
- [ ] 多样化提示词手动测试
- [ ] 模型大小适合部署
- [ ] 推理速度可接受

## 基准解释

### Open LLM Leaderboard 范围

| 分数 | 质量 |
|------|------|
| <60 | 差 - 可能有问题 |
| 60-65 | 低于平均 |
| 65-70 | 平均 |
| 70-75 | 良好 |
| 75-80 | 优秀 |
| >80 | 最先进 |

### MT-Bench 范围

| 分数 | 质量 |
|------|------|
| <6.0 | 对话质量差 |
| 6.0-7.0 | 可接受 |
| 7.0-8.0 | 良好 |
| 8.0-9.0 | 优秀 |
| >9.0 | 接近人类水平 |

## 资源

- **lm-evaluation-harness**：https://github.com/EleutherAI/lm-evaluation-harness
- **MT-Bench**：https://github.com/lm-sys/FastChat
- **HumanEval**：https://github.com/openai/human-eval
- **Open LLM Leaderboard**：https://huggingface.co/spaces/HuggingFaceH4/open_llm_leaderboard
