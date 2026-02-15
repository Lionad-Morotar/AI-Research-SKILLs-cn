# LangSmith 高级用法指南

## 自定义评估器

### 简单自定义评估器

```python
from langsmith import evaluate

def accuracy_evaluator(run, example):
    """检查预测是否与参考答案匹配。"""
    prediction = run.outputs.get("answer", "")
    reference = example.outputs.get("answer", "")

    score = 1.0 if prediction.strip().lower() == reference.strip().lower() else 0.0

    return {
        "key": "accuracy",
        "score": score,
        "comment": f"Predicted: {prediction[:50]}..."
    }

results = evaluate(
    my_model,
    data="test-dataset",
    evaluators=[accuracy_evaluator]
)
```

### 使用大语言模型作为评判的评估器

```python
from langsmith import evaluate
from openai import OpenAI

client = OpenAI()

def llm_judge_evaluator(run, example):
    """使用大语言模型评估响应质量。"""
    prediction = run.outputs.get("answer", "")
    question = example.inputs.get("question", "")
    reference = example.outputs.get("answer", "")

    prompt = f"""Evaluate the following response for accuracy and helpfulness.

Question: {question}
Reference Answer: {reference}
Model Response: {prediction}

Rate on a scale of 1-5:
1 = Completely wrong
5 = Perfect answer

Respond with just the number."""

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=10
    )

    try:
        score = int(response.choices[0].message.content.strip()) / 5.0
    except ValueError:
        score = 0.5

    return {
        "key": "llm_judge",
        "score": score,
        "comment": response.choices[0].message.content
    }

results = evaluate(
    my_model,
    data="test-dataset",
    evaluators=[llm_judge_evaluator]
)
```

### 异步评估器

```python
from langsmith import aevaluate
import asyncio

async def async_evaluator(run, example):
    """用于并发评估的异步评估器。"""
    prediction = run.outputs.get("answer", "")

    # 异步操作（例如 API 调用）
    score = await compute_similarity_async(prediction, example.outputs["answer"])

    return {"key": "similarity", "score": score}

async def run_async_eval():
    results = await aevaluate(
        async_model,
        data="test-dataset",
        evaluators=[async_evaluator],
        max_concurrency=10
    )
    return results

results = asyncio.run(run_async_eval())
```

### 多返回值

```python
def comprehensive_evaluator(run, example):
    """返回多个评估结果。"""
    prediction = run.outputs.get("answer", "")
    reference = example.outputs.get("answer", "")

    return [
        {"key": "exact_match", "score": 1.0 if prediction == reference else 0.0},
        {"key": "length_ratio", "score": min(len(prediction) / max(len(reference), 1), 1.0)},
        {"key": "contains_reference", "score": 1.0 if reference.lower() in prediction.lower() else 0.0}
    ]
```

## 汇总评估器

```python
def summary_evaluator(runs, examples):
    """计算所有运行的聚合指标。"""
    total_latency = sum(
        (run.end_time - run.start_time).total_seconds()
        for run in runs if run.end_time and run.start_time
    )

    avg_latency = total_latency / len(runs) if runs else 0

    return {
        "key": "avg_latency",
        "score": avg_latency
    }

results = evaluate(
    my_model,
    data="test-dataset",
    evaluators=[accuracy_evaluator],
    summary_evaluators=[summary_evaluator]
)
```

## 比较评估

```python
from langsmith import evaluate_comparative

def pairwise_judge(runs, example):
    """比较两个模型的输出。"""
    output_a = runs[0].outputs.get("answer", "")
    output_b = runs[1].outputs.get("answer", "")
    reference = example.outputs.get("answer", "")

    # 使用大语言模型进行比较
    prompt = f"""Compare these two answers to the question.

Question: {example.inputs['question']}
Reference: {reference}

Answer A: {output_a}
Answer B: {output_b}

Which is better? Respond with 'A', 'B', or 'TIE'."""

    response = llm.invoke(prompt)

    if "A" in response:
        return {"key": "preference", "scores": {"model_a": 1.0, "model_b": 0.0}}
    elif "B" in response:
        return {"key": "preference", "scores": {"model_a": 0.0, "model_b": 1.0}}
    else:
        return {"key": "preference", "scores": {"model_a": 0.5, "model_b": 0.5}}

results = evaluate_comparative(
    ["experiment-a-id", "experiment-b-id"],
    evaluators=[pairwise_judge]
)
```

## 高级追踪

### 运行树

```python
from langsmith import RunTree

# 创建根运行
root = RunTree(
    name="complex_pipeline",
    run_type="chain",
    inputs={"query": "What is AI?"},
    project_name="my-project"
)

# 创建子运行
child = root.create_child(
    name="retrieval_step",
    run_type="retriever",
    inputs={"query": "What is AI?"}
)

# 执行并记录
docs = retriever.invoke("What is AI?")
child.end(outputs={"documents": docs})

# 另一个子运行
llm_child = root.create_child(
    name="llm_call",
    run_type="llm",
    inputs={"prompt": f"Context: {docs}\n\nQuestion: What is AI?"}
)

response = llm.invoke(...)
llm_child.end(outputs={"response": response})

# 结束根运行
root.end(outputs={"answer": response})
```

### 分布式追踪

```python
from langsmith import get_current_run_tree
from langsmith.run_helpers import get_tracing_context

# 获取当前追踪上下文
context = get_tracing_context()
run_tree = get_current_run_tree()

# 传递给另一个服务
trace_headers = {
    "langsmith-trace": run_tree.trace_id,
    "langsmith-parent": run_tree.id
}

# 在接收服务中
from langsmith import RunTree

child_run = RunTree(
    name="remote_operation",
    run_type="tool",
    parent_run_id=headers["langsmith-parent"],
    trace_id=headers["langsmith-trace"]
)
```

### 附件

```python
from langsmith import Client

client = Client()

# 将文件附加到示例
client.create_example(
    inputs={"query": "Describe this image"},
    outputs={"description": "A sunset over mountains"},
    attachments={
        "image": ("image/jpeg", image_bytes)
    },
    dataset_id=dataset.id
)

# 附加到运行
from langsmith import traceable

@traceable(dangerously_allow_filesystem=True)
def process_file(file_path: str):
    with open(file_path, "rb") as f:
        return {"result": analyze(f.read())}
```

## Hub 提示词

### 拉取和使用提示词

```python
from langsmith import Client

client = Client()

# 从 Hub 拉取提示词
prompt = client.pull_prompt("langchain-ai/rag-prompt")

# 使用提示词
response = prompt.invoke({
    "context": "Python is a programming language...",
    "question": "What is Python?"
})
```

### 推送提示词

```python
from langchain_core.prompts import ChatPromptTemplate

# 创建提示词
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful {role}."),
    ("user", "{question}")
])

# 推送到 Hub
client.push_prompt("my-org/my-prompt", object=prompt)

# 带标签推送
client.push_prompt(
    "my-org/my-prompt",
    object=prompt,
    tags=["production", "v2"]
)
```

### 版本化提示词

```python
# 拉取特定版本
prompt_v1 = client.pull_prompt("my-org/my-prompt", commit_hash="abc123")

# 拉取最新版本
prompt_latest = client.pull_prompt("my-org/my-prompt")

# 比较版本
print(f"V1 template: {prompt_v1}")
print(f"Latest template: {prompt_latest}")
```

## 数据集管理

### 从运行创建

```python
from langsmith import Client

client = Client()

# 从现有运行创建数据集
runs = client.list_runs(
    project_name="production",
    filter='and(eq(feedback_key, "user_rating"), gt(feedback_score, 0.8))'
)

# 转换为示例
examples = []
for run in runs:
    examples.append({
        "inputs": run.inputs,
        "outputs": run.outputs
    })

# 创建数据集
dataset = client.create_dataset("high-quality-examples")
client.create_examples(
    inputs=[e["inputs"] for e in examples],
    outputs=[e["outputs"] for e in examples],
    dataset_id=dataset.id
)
```

### 数据集划分

```python
from langsmith import Client
import random

client = Client()

# 获取所有示例
examples = list(client.list_examples(dataset_name="my-dataset"))
random.shuffle(examples)

# 划分
train_size = int(0.8 * len(examples))
train_examples = examples[:train_size]
test_examples = examples[train_size:]

# 创建划分后的数据集
train_dataset = client.create_dataset("my-dataset-train")
test_dataset = client.create_dataset("my-dataset-test")

for ex in train_examples:
    client.create_example(inputs=ex.inputs, outputs=ex.outputs, dataset_id=train_dataset.id)

for ex in test_examples:
    client.create_example(inputs=ex.inputs, outputs=ex.outputs, dataset_id=test_dataset.id)
```

### 从 CSV 上传

```python
from langsmith import Client

client = Client()

# 直接上传 CSV
dataset = client.upload_csv(
    csv_file="./qa_data.csv",
    input_keys=["question"],
    output_keys=["answer"],
    name="qa-dataset",
    description="QA pairs from CSV"
)
```

## 过滤和查询

### 运行过滤

```python
from langsmith import Client

client = Client()

# 复杂过滤
runs = client.list_runs(
    project_name="production",
    filter='and(eq(status, "success"), gt(latency, 2.0))',
    execution_order=1,  # 仅根运行
    start_time="2024-01-01T00:00:00Z",
    end_time="2024-12-31T23:59:59Z"
)

# 按标签过滤
runs = client.list_runs(
    project_name="production",
    filter='has(tags, "production")'
)

# 按错误过滤
runs = client.list_runs(
    project_name="production",
    filter='eq(status, "error")'
)
```

### 反馈查询

```python
# 获取具有特定反馈的运行
runs = client.list_runs(
    project_name="production",
    filter='and(eq(feedback_key, "user_rating"), lt(feedback_score, 0.5))'
)

# 聚合反馈
from collections import defaultdict

feedback_by_key = defaultdict(list)
for feedback in client.list_feedback(project_name="production"):
    feedback_by_key[feedback.key].append(feedback.score)

for key, scores in feedback_by_key.items():
    print(f"{key}: avg={sum(scores)/len(scores):.2f}, count={len(scores)}")
```

## OpenTelemetry 集成

```python
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from langsmith import Client

# 设置 OTel
provider = TracerProvider()
trace.set_tracer_provider(provider)

# 创建带 OTel 集成的客户端
client = Client(otel_tracer_provider=provider)

# 追踪将同时导出到 LangSmith 和 OTel 后端
```

## 多租户设置

```python
from langsmith import Client

# 配置多个端点
api_urls = {
    "https://api-team1.langsmith.com": "api_key_1",
    "https://api-team2.langsmith.com": "api_key_2"
}

# 客户端写入所有端点
client = Client(api_urls=api_urls)

# 所有操作复制到所有端点
client.create_run(
    name="shared_operation",
    run_type="chain",
    inputs={"query": "test"}
)
```

## 批量操作

```python
from langsmith import Client

client = Client()

# 批量创建示例
inputs = [{"q": f"Question {i}"} for i in range(1000)]
outputs = [{"a": f"Answer {i}"} for i in range(1000)]

client.create_examples(
    inputs=inputs,
    outputs=outputs,
    dataset_id=dataset.id
)

# 批量更新示例
example_ids = [ex.id for ex in client.list_examples(dataset_id=dataset.id)]
client.update_examples(
    example_ids=example_ids,
    metadata=[{"updated": True} for _ in example_ids]
)

# 批量删除
client.delete_examples(example_ids=example_ids[:100])
```

## 缓存和性能

```python
from langsmith import Client
from functools import lru_cache

client = Client()

# 缓存数据集查找
@lru_cache(maxsize=100)
def get_dataset_id(name: str) -> str:
    dataset = client.read_dataset(dataset_name=name)
    return str(dataset.id)

# 为高吞吐量启用批量追踪
client = Client(auto_batch_tracing=True)

# 控制批量大小
import os
os.environ["LANGSMITH_BATCH_SIZE"] = "100"
os.environ["LANGSMITH_BATCH_INTERVAL_MS"] = "1000"
```
