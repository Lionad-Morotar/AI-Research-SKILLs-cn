---
name: phoenix-observability
description: 开源 AI 可观测性平台，用于大语言模型追踪、评估和监控。适用于调试需要详细追踪的大语言模型应用、在数据集上运行评估，或通过实时洞察监控生产环境 AI 系统。
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [可观测性, Phoenix, Arize, 追踪, 评估, 监控, LLM Ops, OpenTelemetry]
dependencies: [arize-phoenix>=12.0.0]
---

# Phoenix - AI 可观测性平台

开源 AI 可观测性和评估平台，用于大语言模型应用，提供追踪、评估、数据集、实验和实时监控功能。

## 何时使用 Phoenix

**使用 Phoenix 的场景：**
- 通过详细追踪调试大语言模型应用问题
- 在数据集上运行系统性评估
- 实时监控生产环境大语言模型系统
- 构建 prompt/模型比较的实验流水线
- 无供应商锁定的自托管可观测性

**核心功能：**
- **追踪**：基于 OpenTelemetry 的追踪收集，支持任何大语言模型框架
- **评估**：基于大语言模型的评估器，用于质量评估
- **数据集**：版本化的测试集，用于回归测试
- **实验**：比较 prompt、模型和配置
- **Playground**：使用多个模型进行交互式 prompt 测试
- **开源**：支持 PostgreSQL 或 SQLite 的自托管方案

**替代方案：**
- **LangSmith**：托管平台，优先支持 LangChain 集成
- **Weights & Biases**：专注于深度学习实验追踪
- **Arize Cloud**：托管的 Phoenix，提供企业级功能
- **MLflow**：通用 ML 生命周期，专注于模型注册

## 快速开始

### 安装

```bash
pip install arize-phoenix

# 带特定后端
pip install arize-phoenix[embeddings]  # 嵌入分析
pip install arize-phoenix-otel         # OpenTelemetry 配置
pip install arize-phoenix-evals        # 评估框架
pip install arize-phoenix-client       # 轻量级 REST 客户端
```

### 启动 Phoenix 服务器

```python
import phoenix as px

# 在 notebook 中启动（ThreadServer 模式）
session = px.launch_app()

# 查看 UI
session.view()  # 嵌入式 iframe
print(session.url)  # http://localhost:6006
```

### 命令行服务器（生产环境）

```bash
# 启动 Phoenix 服务器
phoenix serve

# 使用 PostgreSQL
export PHOENIX_SQL_DATABASE_URL="postgresql://user:pass@host/db"
phoenix serve --port 6006
```

### 基础追踪

```python
from phoenix.otel import register
from openinference.instrumentation.openai import OpenAIInstrumentor

# 配置 OpenTelemetry 连接 Phoenix
tracer_provider = register(
    project_name="my-llm-app",
    endpoint="http://localhost:6006/v1/traces"
)

# 埋点 OpenAI SDK
OpenAIInstrumentor().instrument(tracer_provider=tracer_provider)

# 所有 OpenAI 调用现在都会被追踪
from openai import OpenAI
client = OpenAI()
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Hello!"}]
)
```

## 核心概念

### 追踪和 Span

**Trace（追踪）** 表示完整的执行流程，而 **Span** 是该追踪中的单个操作。

```python
from phoenix.otel import register
from opentelemetry import trace

# 设置追踪
tracer_provider = register(project_name="my-app")
tracer = trace.get_tracer(__name__)

# 创建自定义 Span
with tracer.start_as_current_span("process_query") as span:
    span.set_attribute("input.value", query)

    # 子 Span 自动嵌套
    with tracer.start_as_current_span("retrieve_context"):
        context = retriever.search(query)

    with tracer.start_as_current_span("generate_response"):
        response = llm.generate(query, context)

    span.set_attribute("output.value", response)
```

### 项目

项目用于组织相关的追踪：

```python
import os
os.environ["PHOENIX_PROJECT_NAME"] = "production-chatbot"

# 或按追踪指定
from phoenix.otel import register
tracer_provider = register(project_name="experiment-v2")
```

## 框架埋点

### OpenAI

```python
from phoenix.otel import register
from openinference.instrumentation.openai import OpenAIInstrumentor

tracer_provider = register()
OpenAIInstrumentor().instrument(tracer_provider=tracer_provider)
```

### LangChain

```python
from phoenix.otel import register
from openinference.instrumentation.langchain import LangChainInstrumentor

tracer_provider = register()
LangChainInstrumentor().instrument(tracer_provider=tracer_provider)

# 所有 LangChain 操作都会被追踪
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model="gpt-4o")
response = llm.invoke("Hello!")
```

### LlamaIndex

```python
from phoenix.otel import register
from openinference.instrumentation.llama_index import LlamaIndexInstrumentor

tracer_provider = register()
LlamaIndexInstrumentor().instrument(tracer_provider=tracer_provider)
```

### Anthropic

```python
from phoenix.otel import register
from openinference.instrumentation.anthropic import AnthropicInstrumentor

tracer_provider = register()
AnthropicInstrumentor().instrument(tracer_provider=tracer_provider)
```

## 评估框架

### 内置评估器

```python
from phoenix.evals import (
    OpenAIModel,
    HallucinationEvaluator,
    RelevanceEvaluator,
    ToxicityEvaluator,
    llm_classify
)

# 设置评估模型
eval_model = OpenAIModel(model="gpt-4o")

# 评估幻觉
hallucination_eval = HallucinationEvaluator(eval_model)
results = hallucination_eval.evaluate(
    input="What is the capital of France?",
    output="The capital of France is Paris.",
    reference="Paris is the capital of France."
)
```

### 自定义评估器

```python
from phoenix.evals import llm_classify

# 定义自定义评估
def evaluate_helpfulness(input_text, output_text):
    template = """
    Evaluate if the response is helpful for the given question.

    Question: {input}
    Response: {output}

    Is this response helpful? Answer 'helpful' or 'not_helpful'.
    """

    result = llm_classify(
        model=eval_model,
        template=template,
        input=input_text,
        output=output_text,
        rails=["helpful", "not_helpful"]
    )
    return result
```

### 在数据集上运行评估

```python
from phoenix import Client
from phoenix.evals import run_evals

client = Client()

# 获取要评估的 Span
spans_df = client.get_spans_dataframe(
    project_name="my-app",
    filter_condition="span_kind == 'LLM'"
)

# 运行评估
eval_results = run_evals(
    dataframe=spans_df,
    evaluators=[
        HallucinationEvaluator(eval_model),
        RelevanceEvaluator(eval_model)
    ],
    provide_explanation=True
)

# 将结果记录回 Phoenix
client.log_evaluations(eval_results)
```

## 数据集和实验

### 创建数据集

```python
from phoenix import Client

client = Client()

# 创建数据集
dataset = client.create_dataset(
    name="qa-test-set",
    description="QA evaluation dataset"
)

# 添加示例
client.add_examples_to_dataset(
    dataset_name="qa-test-set",
    examples=[
        {
            "input": {"question": "What is Python?"},
            "output": {"answer": "A programming language"}
        },
        {
            "input": {"question": "What is ML?"},
            "output": {"answer": "Machine learning"}
        }
    ]
)
```

### 运行实验

```python
from phoenix import Client
from phoenix.experiments import run_experiment

client = Client()

def my_model(input_data):
    """你的模型函数。"""
    question = input_data["question"]
    return {"answer": generate_answer(question)}

def accuracy_evaluator(input_data, output, expected):
    """自定义评估器。"""
    return {
        "score": 1.0 if expected["answer"].lower() in output["answer"].lower() else 0.0,
        "label": "correct" if expected["answer"].lower() in output["answer"].lower() else "incorrect"
    }

# 运行实验
results = run_experiment(
    dataset_name="qa-test-set",
    task=my_model,
    evaluators=[accuracy_evaluator],
    experiment_name="baseline-v1"
)

print(f"Average accuracy: {results.aggregate_metrics['accuracy']}")
```

## 客户端 API

### 查询追踪和 Span

```python
from phoenix import Client

client = Client(endpoint="http://localhost:6006")

# 获取 Span 作为 DataFrame
spans_df = client.get_spans_dataframe(
    project_name="my-app",
    filter_condition="span_kind == 'LLM'",
    limit=1000
)

# 获取特定 Span
span = client.get_span(span_id="abc123")

# 获取追踪
trace = client.get_trace(trace_id="xyz789")
```

### 记录反馈

```python
from phoenix import Client

client = Client()

# 记录用户反馈
client.log_annotation(
    span_id="abc123",
    name="user_rating",
    annotator_kind="HUMAN",
    score=0.8,
    label="helpful",
    metadata={"comment": "Good response"}
)
```

### 导出数据

```python
# 导出到 pandas
df = client.get_spans_dataframe(project_name="my-app")

# 导出追踪
traces = client.list_traces(project_name="my-app")
```

## 生产环境部署

### Docker

```bash
docker run -p 6006:6006 arizephoenix/phoenix:latest
```

### 使用 PostgreSQL

```bash
# 设置数据库 URL
export PHOENIX_SQL_DATABASE_URL="postgresql://user:pass@host:5432/phoenix"

# 启动服务器
phoenix serve --host 0.0.0.0 --port 6006
```

### 环境变量

| 变量 | 描述 | 默认值 |
|----------|-------------|---------|
| `PHOENIX_PORT` | HTTP 服务器端口 | `6006` |
| `PHOENIX_HOST` | 服务器绑定地址 | `127.0.0.1` |
| `PHOENIX_GRPC_PORT` | gRPC/OTLP 端口 | `4317` |
| `PHOENIX_SQL_DATABASE_URL` | 数据库连接 | SQLite temp |
| `PHOENIX_WORKING_DIR` | 数据存储目录 | OS temp |
| `PHOENIX_ENABLE_AUTH` | 启用认证 | `false` |
| `PHOENIX_SECRET` | JWT 签名密钥 | 启用认证时必填 |

### 启用认证

```bash
export PHOENIX_ENABLE_AUTH=true
export PHOENIX_SECRET="your-secret-key-min-32-chars"
export PHOENIX_ADMIN_SECRET="admin-bootstrap-token"

phoenix serve
```

## 最佳实践

1. **使用项目**：按环境（开发/预发布/生产）分离追踪
2. **添加元数据**：包含用户 ID、会话 ID 以便调试
3. **定期评估**：在 CI/CD 中运行自动化评估
4. **版本化数据集**：跟踪测试集的变更历史
5. **监控成本**：通过 Phoenix 仪表板追踪 token 使用量
6. **自托管**：生产环境部署使用 PostgreSQL

## 常见问题

**追踪未显示：**
```python
from phoenix.otel import register

# 验证端点
tracer_provider = register(
    project_name="my-app",
    endpoint="http://localhost:6006/v1/traces"  # 正确的端点
)

# 强制刷新
from opentelemetry import trace
trace.get_tracer_provider().force_flush()
```

**Notebook 中内存占用过高：**
```python
# 完成后关闭会话
session = px.launch_app()
# ... 执行工作 ...
session.close()
px.close_app()
```

**数据库连接问题：**
```bash
# 验证 PostgreSQL 连接
psql $PHOENIX_SQL_DATABASE_URL -c "SELECT 1"

# 检查 Phoenix 日志
phoenix serve --log-level debug
```

## 参考资料

- **[高级用法](references/advanced-usage.md)** - 自定义评估器、实验、生产环境设置
- **[故障排除](references/troubleshooting.md)** - 常见问题、调试、性能优化

## 资源

- **文档**: https://docs.arize.com/phoenix
- **仓库**: https://github.com/Arize-ai/phoenix
- **Docker Hub**: https://hub.docker.com/r/arizephoenix/phoenix
- **版本**: 12.0.0+
- **许可证**: Apache 2.0
