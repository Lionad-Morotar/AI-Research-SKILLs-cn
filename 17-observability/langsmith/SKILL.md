---
name: langsmith-observability
description: 用于追踪、评估和监控的大语言模型可观测性平台。在调试大语言模型应用、根据数据集评估模型输出、监控生产系统或为 AI 应用构建系统性测试流水线时使用。
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [可观测性, LangSmith, 追踪, 评估, 监控, 调试, 测试, LLM运维, 生产环境]
dependencies: [langsmith>=0.2.0]
---

# LangSmith - 大语言模型可观测性平台

用于调试、评估和监控语言模型及 AI 应用的开发平台。

## 何时使用 LangSmith

**在以下情况使用 LangSmith：**
- 调试大语言模型应用问题（提示词、链、智能体）
- 根据数据集系统性评估模型输出
- 监控生产环境的大语言模型系统
- 为 AI 功能构建回归测试
- 分析延迟、token 使用量和成本
- 协作进行提示词工程

**核心功能：**
- **追踪**：捕获所有大语言模型调用的输入、输出和延迟
- **评估**：使用内置和自定义评估器进行系统性测试
- **数据集**：从生产追踪记录创建测试集或手动创建
- **监控**：在生产环境中追踪指标、错误和成本
- **集成**：支持 OpenAI、Anthropic、LangChain、LlamaIndex

**替代方案：**
- **Weights & Biases**：深度学习实验追踪、模型训练
- **MLflow**：通用机器学习生命周期、模型注册中心
- **Arize/WhyLabs**：机器学习监控、数据漂移检测

## 快速开始

### 安装

```bash
pip install langsmith

# 设置环境变量
export LANGSMITH_API_KEY="your-api-key"
export LANGSMITH_TRACING=true
```

### 使用 @traceable 进行基础追踪

```python
from langsmith import traceable
from openai import OpenAI

client = OpenAI()

@traceable
def generate_response(prompt: str) -> str:
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content

# 自动追踪到 LangSmith
result = generate_response("What is machine learning?")
```

### OpenAI 包装器（自动追踪）

```python
from langsmith.wrappers import wrap_openai
from openai import OpenAI

# 包装客户端以实现自动追踪
client = wrap_openai(OpenAI())

# 所有调用自动追踪
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Hello!"}]
)
```

## 核心概念

### 运行和追踪

**运行（run）** 是单个执行单元（大语言模型调用、链、工具）。运行形成分层的**追踪（trace）**，展示完整的执行流程。

```python
from langsmith import traceable

@traceable(run_type="chain")
def process_query(query: str) -> str:
    # 父运行
    context = retrieve_context(query)  # 子运行
    response = generate_answer(query, context)  # 子运行
    return response

@traceable(run_type="retriever")
def retrieve_context(query: str) -> list:
    return vector_store.search(query)

@traceable(run_type="llm")
def generate_answer(query: str, context: list) -> str:
    return llm.invoke(f"Context: {context}\n\nQuestion: {query}")
```

### 项目

项目用于组织相关的运行。可通过环境变量或代码设置：

```python
import os
os.environ["LANGSMITH_PROJECT"] = "my-project"

# 或按函数设置
@traceable(project_name="my-project")
def my_function():
    pass
```

## 客户端 API

```python
from langsmith import Client

client = Client()

# 列出运行
runs = list(client.list_runs(
    project_name="my-project",
    filter='eq(status, "success")',
    limit=100
))

# 获取运行详情
run = client.read_run(run_id="...")

# 创建反馈
client.create_feedback(
    run_id="...",
    key="correctness",
    score=0.9,
    comment="Good answer"
)
```

## 数据集和评估

### 创建数据集

```python
from langsmith import Client

client = Client()

# 创建数据集
dataset = client.create_dataset("qa-test-set", description="QA evaluation")

# 添加示例
client.create_examples(
    inputs=[
        {"question": "What is Python?"},
        {"question": "What is ML?"}
    ],
    outputs=[
        {"answer": "A programming language"},
        {"answer": "Machine learning"}
    ],
    dataset_id=dataset.id
)
```

### 运行评估

```python
from langsmith import evaluate

def my_model(inputs: dict) -> dict:
    # 你的模型逻辑
    return {"answer": generate_answer(inputs["question"])}

def correctness_evaluator(run, example):
    prediction = run.outputs["answer"]
    reference = example.outputs["answer"]
    score = 1.0 if reference.lower() in prediction.lower() else 0.0
    return {"key": "correctness", "score": score}

results = evaluate(
    my_model,
    data="qa-test-set",
    evaluators=[correctness_evaluator],
    experiment_prefix="v1"
)

print(f"Average score: {results.aggregate_metrics['correctness']}")
```

### 内置评估器

```python
from langsmith.evaluation import LangChainStringEvaluator

# 使用 LangChain 评估器
results = evaluate(
    my_model,
    data="qa-test-set",
    evaluators=[
        LangChainStringEvaluator("qa"),
        LangChainStringEvaluator("cot_qa")
    ]
)
```

## 高级追踪

### 追踪上下文

```python
from langsmith import tracing_context

with tracing_context(
    project_name="experiment-1",
    tags=["production", "v2"],
    metadata={"version": "2.0"}
):
    # 所有可追踪调用继承上下文
    result = my_function()
```

### 手动运行

```python
from langsmith import trace

with trace(
    name="custom_operation",
    run_type="tool",
    inputs={"query": "test"}
) as run:
    result = do_something()
    run.end(outputs={"result": result})
```

### 处理输入/输出

```python
def sanitize_inputs(inputs: dict) -> dict:
    if "password" in inputs:
        inputs["password"] = "***"
    return inputs

@traceable(process_inputs=sanitize_inputs)
def login(username: str, password: str):
    return authenticate(username, password)
```

### 采样

```python
import os
os.environ["LANGSMITH_TRACING_SAMPLING_RATE"] = "0.1"  # 10% 采样
```

## LangChain 集成

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

# 设置 LANGSMITH_TRACING=true 后自动启用追踪
llm = ChatOpenAI(model="gpt-4o")
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    ("user", "{input}")
])

chain = prompt | llm

# 所有链运行自动追踪
response = chain.invoke({"input": "Hello!"})
```

## 生产环境监控

### Hub 提示词

```python
from langsmith import Client

client = Client()

# 从 hub 拉取提示词
prompt = client.pull_prompt("my-org/qa-prompt")

# 在应用中使用
result = prompt.invoke({"question": "What is AI?"})
```

### 异步客户端

```python
from langsmith import AsyncClient

async def main():
    client = AsyncClient()

    runs = []
    async for run in client.list_runs(project_name="my-project"):
        runs.append(run)

    return runs
```

### 反馈收集

```python
from langsmith import Client

client = Client()

# 收集用户反馈
def record_feedback(run_id: str, user_rating: int, comment: str = None):
    client.create_feedback(
        run_id=run_id,
        key="user_rating",
        score=user_rating / 5.0,  # 归一化到 0-1
        comment=comment
    )

# 在你的应用中
record_feedback(run_id="...", user_rating=4, comment="Helpful response")
```

## 测试集成

### Pytest 集成

```python
from langsmith import test

@test
def test_qa_accuracy():
    result = my_qa_function("What is Python?")
    assert "programming" in result.lower()
```

### CI/CD 中的评估

```python
from langsmith import evaluate

def run_evaluation():
    results = evaluate(
        my_model,
        data="regression-test-set",
        evaluators=[accuracy_evaluator]
    )

    # 如果准确率下降则 CI 失败
    assert results.aggregate_metrics["accuracy"] >= 0.9, \
        f"Accuracy {results.aggregate_metrics['accuracy']} below threshold"
```

## 最佳实践

1. **结构化命名** - 使用一致的项目/运行命名约定
2. **添加元数据** - 包含版本、环境、用户信息
3. **生产环境采样** - 使用采样率控制数据量
4. **创建数据集** - 从有趣的生产案例构建测试集
5. **自动化评估** - 在 CI/CD 流水线中运行评估
6. **监控成本** - 追踪 token 使用量和延迟趋势

## 常见问题

**追踪未出现：**
```python
import os
# 确保追踪已启用
os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_API_KEY"] = "your-key"

# 验证连接
from langsmith import Client
client = Client()
print(client.list_projects())  # 应该正常工作
```

**追踪导致高延迟：**
```python
# 启用后台批处理（默认）
from langsmith import Client
client = Client(auto_batch_tracing=True)

# 或使用采样
os.environ["LANGSMITH_TRACING_SAMPLING_RATE"] = "0.1"
```

**大型负载：**
```python
# 隐藏敏感/大型字段
@traceable(
    process_inputs=lambda x: {k: v for k, v in x.items() if k != "large_field"}
)
def my_function(data):
    pass
```

## 参考资料

- **[高级用法](references/advanced-usage.md)** - 自定义评估器、分布式追踪、hub 提示词
- **[故障排除](references/troubleshooting.md)** - 常见问题、调试、性能

## 资源

- **文档**：https://docs.smith.langchain.com
- **Python SDK**：https://github.com/langchain-ai/langsmith-sdk
- **Web 应用**：https://smith.langchain.com
- **版本**：0.2.0+
- **许可证**：MIT
