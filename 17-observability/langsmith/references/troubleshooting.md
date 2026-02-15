# LangSmith 故障排除指南

## 安装问题

### 找不到包

**错误**：`ModuleNotFoundError: No module named 'langsmith'`

**解决方案**：
```bash
pip install langsmith

# 验证安装
python -c "import langsmith; print(langsmith.__version__)"
```

### 版本冲突

**错误**：`ImportError: cannot import name 'traceable' from 'langsmith'`

**解决方案**：
```bash
# 升级到最新版本
pip install -U langsmith

# 检查冲突
pip check

# 如果存在冲突，创建干净的环境
python -m venv venv
source venv/bin/activate
pip install langsmith
```

## 认证问题

### 找不到 API Key

**错误**：`LangSmithAuthError: Authentication failed`

**解决方案**：

1. **设置环境变量**：
```bash
export LANGSMITH_API_KEY="your-api-key"

# 或在 .env 文件中
LANGSMITH_API_KEY=your-api-key
```

2. **直接传递给客户端**：
```python
from langsmith import Client

client = Client(api_key="your-api-key")
```

3. **验证 key 是否已设置**：
```python
import os
print(os.environ.get("LANGSMITH_API_KEY", "NOT SET"))
```

### 无效的 API Key

**错误**：`LangSmithAuthError: 401 Unauthorized`

**解决方案**：
```bash
# 在 https://smith.langchain.com/settings 验证 key

# 测试连接
python -c "from langsmith import Client; c = Client(); print(list(c.list_projects()))"
```

### 错误的端点

**错误**：`LangSmithConnectionError: Connection refused`

**解决方案**：
```python
import os

# 默认端点
os.environ["LANGSMITH_ENDPOINT"] = "https://api.smith.langchain.com"

# 或用于自托管
os.environ["LANGSMITH_ENDPOINT"] = "https://your-langsmith-instance.com"
```

## 追踪问题

### 追踪未显示

**问题**：被追踪的函数没有出现在 LangSmith 中。

**解决方案**：

1. **启用追踪**：
```python
import os
os.environ["LANGSMITH_TRACING"] = "true"

# 验证
print(os.environ.get("LANGSMITH_TRACING"))
```

2. **检查项目名称**：
```python
import os
os.environ["LANGSMITH_PROJECT"] = "my-project"

# 或在装饰器中
from langsmith import traceable

@traceable(project_name="my-project")
def my_function():
    pass
```

3. **刷新待处理的追踪**：
```python
from langsmith import Client

client = Client()
client.flush()  # 等待所有待处理的追踪发送完成
```

4. **验证连接**：
```python
from langsmith import Client

client = Client()
try:
    projects = list(client.list_projects())
    print(f"已连接！找到 {len(projects)} 个项目")
except Exception as e:
    print(f"连接失败：{e}")
```

### 缺少子运行

**问题**：嵌套函数调用没有显示为子运行。

**解决方案**：
```python
from langsmith import traceable

# 所有嵌套函数必须被装饰
@traceable
def parent_function():
    child_function()  # 这将成为子运行

@traceable
def child_function():
    pass

# 或使用追踪上下文
from langsmith import trace

with trace("parent", run_type="chain") as parent:
    with trace("child", run_type="tool") as child:
        # 子运行自动嵌套在父运行下
        pass
```

### 异步追踪问题

**问题**：异步函数没有被正确追踪。

**解决方案**：
```python
from langsmith import traceable
import asyncio

# 装饰器适用于异步函数
@traceable
async def async_function():
    await asyncio.sleep(1)
    return "done"

# 用于异步上下文
from langsmith import AsyncClient

async def main():
    client = AsyncClient()
    async for run in client.list_runs(project_name="my-project"):
        print(run.name)

asyncio.run(main())
```

## 评估问题

### 找不到数据集

**错误**：`LangSmithNotFoundError: Dataset 'xyz' not found`

**解决方案**：
```python
from langsmith import Client

client = Client()

# 列出可用数据集
for dataset in client.list_datasets():
    print(f"数据集：{dataset.name}，ID：{dataset.id}")

# 使用正确的名称或 ID
results = evaluate(
    my_model,
    data="correct-dataset-name",  # 或使用数据集 ID
    evaluators=[my_evaluator]
)
```

### 评估器错误

**问题**：自定义评估器静默失败。

**解决方案**：
```python
def safe_evaluator(run, example):
    try:
        prediction = run.outputs.get("answer", "")
        reference = example.outputs.get("answer", "")

        if not prediction or not reference:
            return {"key": "accuracy", "score": 0.0, "comment": "缺少数据"}

        score = compute_score(prediction, reference)
        return {"key": "accuracy", "score": score}

    except Exception as e:
        # 将错误作为注释返回而不是崩溃
        return {
            "key": "accuracy",
            "score": 0.0,
            "comment": f"评估器错误：{str(e)}"
        }
```

### 评估超时

**问题**：评估挂起或超时。

**解决方案**：
```python
from langsmith import evaluate
import asyncio

# 使用带超时的异步评估
async def run_with_timeout():
    try:
        results = await asyncio.wait_for(
            aevaluate(my_model, data="test-set", evaluators=[my_evaluator]),
            timeout=300  # 5 分钟
        )
        return results
    except asyncio.TimeoutError:
        print("评估超时")
        return None

# 或降低并发数
results = evaluate(
    my_model,
    data="test-set",
    evaluators=[my_evaluator],
    max_concurrency=5  # 从默认值降低
)
```

## 性能问题

### 追踪导致高延迟

**问题**：追踪增加了显著的延迟。

**解决方案**：

1. **启用后台批处理**（默认）：
```python
from langsmith import Client

client = Client(auto_batch_tracing=True)
```

2. **使用采样**：
```python
import os
os.environ["LANGSMITH_TRACING_SAMPLING_RATE"] = "0.1"  # 10% 的追踪
```

3. **减少负载大小**：
```python
from langsmith import traceable

def truncate_inputs(inputs):
    return {k: str(v)[:1000] for k, v in inputs.items()}

@traceable(process_inputs=truncate_inputs)
def my_function(large_input):
    pass
```

### 内存问题

**问题**：评估期间内存使用率高。

**解决方案**：
```python
from langsmith import evaluate

# 以较小的批次处理
def evaluate_in_batches(model, dataset_name, batch_size=100):
    from langsmith import Client
    client = Client()

    examples = list(client.list_examples(dataset_name=dataset_name))

    all_results = []
    for i in range(0, len(examples), batch_size):
        batch = examples[i:i + batch_size]
        results = evaluate(
            model,
            data=batch,
            evaluators=[my_evaluator]
        )
        all_results.extend(results)

        # 清理内存
        import gc
        gc.collect()

    return all_results
```

### 速率限制

**错误**：`LangSmithRateLimitError: 429 Too Many Requests`

**解决方案**：
```python
import time
from langsmith import Client

client = Client()

def retry_with_backoff(func, max_retries=5):
    for attempt in range(max_retries):
        try:
            return func()
        except Exception as e:
            if "429" in str(e):
                wait_time = 2 ** attempt
                print(f"被限流，等待 {wait_time}秒...")
                time.sleep(wait_time)
            else:
                raise
    raise Exception("超过最大重试次数")

# 用于操作
retry_with_backoff(lambda: client.create_run(...))
```

## 数据问题

### 负载过大错误

**错误**：`PayloadTooLarge: Request payload exceeds maximum size`

**解决方案**：
```python
from langsmith import traceable

def limit_size(data, max_chars=10000):
    if isinstance(data, str):
        return data[:max_chars]
    elif isinstance(data, dict):
        return {k: limit_size(v, max_chars // len(data)) for k, v in data.items()}
    elif isinstance(data, list):
        return [limit_size(item, max_chars // len(data)) for item in data[:100]]
    return data

@traceable(
    process_inputs=limit_size,
    process_outputs=limit_size
)
def process_large_data(data):
    return large_result
```

### 序列化错误

**错误**：`TypeError: Object of type X is not JSON serializable`

**解决方案**：
```python
import json
from datetime import datetime
import numpy as np

def serialize_value(obj):
    if isinstance(obj, datetime):
        return obj.isoformat()
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif hasattr(obj, "__dict__"):
        return obj.__dict__
    return str(obj)

def safe_serialize(data):
    return json.loads(json.dumps(data, default=serialize_value))

@traceable(
    process_inputs=safe_serialize,
    process_outputs=safe_serialize
)
def my_function(complex_input):
    return complex_output
```

## 网络问题

### 连接超时

**错误**：`LangSmithRequestTimeout: Connection timed out`

**解决方案**：
```python
from langsmith import Client

# 增加超时时间
client = Client(timeout_ms=60000)  # 60 秒

# 或通过环境变量设置
import os
os.environ["LANGSMITH_TIMEOUT_MS"] = "60000"
```

### SSL 证书错误

**错误**：`SSLCertVerificationError`

**解决方案**：
```python
# 用于自签名证书（不推荐用于生产环境）
import os
os.environ["LANGSMITH_VERIFY_SSL"] = "false"

# 更好的做法：将证书添加到受信任存储
# 或使用正确的 CA 签名证书
```

### 代理配置

**问题**：位于企业代理后面。

**解决方案**：
```python
import os

# 设置代理环境变量
os.environ["HTTP_PROXY"] = "http://proxy.company.com:8080"
os.environ["HTTPS_PROXY"] = "http://proxy.company.com:8080"

# 然后正常使用客户端
from langsmith import Client
client = Client()
```

## 调试技巧

### 启用调试日志

```python
import logging

logging.basicConfig(level=logging.DEBUG)
logging.getLogger("langsmith").setLevel(logging.DEBUG)
```

### 验证配置

```python
from langsmith import Client
import os

print("配置：")
print(f"  API Key：{'已设置' if os.environ.get('LANGSMITH_API_KEY') else '未设置'}")
print(f"  端点：{os.environ.get('LANGSMITH_ENDPOINT', '默认')}")
print(f"  项目：{os.environ.get('LANGSMITH_PROJECT', '默认')}")
print(f"  追踪：{os.environ.get('LANGSMITH_TRACING', '未设置')}")

# 测试连接
client = Client()
try:
    info = client.info
    print(f"  已连接：是")
    print(f"  版本：{info}")
except Exception as e:
    print(f"  已连接：否（{e}）")
```

### 测试简单追踪

```python
from langsmith import traceable
import os

os.environ["LANGSMITH_TRACING"] = "true"

@traceable
def test_trace():
    return "Hello, LangSmith!"

# 运行并检查 LangSmith UI
result = test_trace()
print(f"结果：{result}")
print("在 LangSmith UI 中查看追踪")
```

## 获取帮助

1. **文档**：https://docs.smith.langchain.com
2. **GitHub Issues**：https://github.com/langchain-ai/langsmith-sdk/issues
3. **Discord**：https://discord.gg/langchain
4. **Stack Overflow**：标签 `langsmith`

### 报告问题

请包含：
- LangSmith SDK 版本：`pip show langsmith`
- Python 版本：`python --version`
- 完整的错误堆栈跟踪
- 最小可复现代码
- 环境（本地、云端等）
