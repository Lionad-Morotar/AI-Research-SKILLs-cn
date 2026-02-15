# Phoenix 故障排除指南

## 安装问题

### 找不到包

**错误**：`ModuleNotFoundError: No module named 'phoenix'`

**解决方案**：
```bash
pip install arize-phoenix

# 验证安装
python -c "import phoenix as px; print(px.__version__)"
```

### 依赖冲突

**错误**：`ImportError: cannot import name 'X' from 'Y'`

**解决方案**：
```bash
# 创建干净的环境
python -m venv venv
source venv/bin/activate

# 安装 Phoenix
pip install arize-phoenix

# 如果使用特定功能
pip install arize-phoenix[embeddings]
pip install arize-phoenix-otel
pip install arize-phoenix-evals
```

### OpenTelemetry 版本冲突

**错误**：`ImportError: cannot import name 'TracerProvider'`

**解决方案**：
```bash
# 确保版本兼容
pip install opentelemetry-api>=1.20.0
pip install opentelemetry-sdk>=1.20.0
pip install arize-phoenix-otel
```

## 服务器问题

### 端口已被占用

**错误**：`OSError: [Errno 48] Address already in use`

**解决方案**：
```bash
# 查找占用端口的进程
lsof -i :6006

# 终止进程
kill -9 <PID>

# 或使用不同端口
phoenix serve --port 6007
```

### 数据库连接失败

**错误**：`sqlalchemy.exc.OperationalError: could not connect to server`

**解决方案**：
```bash
# 对于 PostgreSQL，验证连接
psql $PHOENIX_SQL_DATABASE_URL -c "SELECT 1"

# 检查环境变量
echo $PHOENIX_SQL_DATABASE_URL

# 对于 SQLite，检查权限
ls -la $PHOENIX_WORKING_DIR
```

### 服务器启动时崩溃

**错误**：`RuntimeError: Event loop is closed`

**解决方案**：
```python
# 在 notebook 中，确保正确的异步处理
import nest_asyncio
nest_asyncio.apply()

import phoenix as px
session = px.launch_app()
```

### 内存问题

**错误**：`MemoryError` 或服务器变慢

**解决方案**：
```bash
# 在 Docker 中增加可用内存
docker run -m 4g arizephoenix/phoenix:latest

# 或清理旧数据
from phoenix import Client
client = Client()
# 删除旧的追踪（参见 advanced-usage.md 中的清理脚本）
```

## 追踪问题

### 追踪未显示

**问题**：已检测的代码运行但在 Phoenix 中没有追踪

**解决方案**：

1. **验证端点**：
```python
from phoenix.otel import register

# 确保端点正确
tracer_provider = register(
    project_name="my-app",
    endpoint="http://localhost:6006/v1/traces"  # 包含 /v1/traces
)
```

2. **强制刷新追踪**：
```python
from opentelemetry import trace

# 强制发送待处理的追踪
trace.get_tracer_provider().force_flush()
```

3. **检查 Phoenix 是否运行**：
```bash
curl http://localhost:6006/healthz
# 应返回 200 OK
```

4. **启用调试日志**：
```python
import logging
logging.basicConfig(level=logging.DEBUG)

from phoenix.otel import register
tracer_provider = register(project_name="debug-test")
```

### 追踪中缺少 Span

**问题**：存在父追踪但缺少子 span

**解决方案**：
```python
from opentelemetry import trace

tracer = trace.get_tracer(__name__)

# 确保 span 正确嵌套
with tracer.start_as_current_span("parent") as parent_span:
    # 子 span 必须在父上下文中创建
    with tracer.start_as_current_span("child"):
        do_something()
```

### 检测不工作

**问题**：框架调用没有被追踪

**解决方案**：
```python
from phoenix.otel import register
from openinference.instrumentation.openai import OpenAIInstrumentor

# 必须在检测之前注册
tracer_provider = register(project_name="my-app")

# 将 tracer_provider 传递给检测器
OpenAIInstrumentor().instrument(tracer_provider=tracer_provider)

# 现在导入并使用 SDK
from openai import OpenAI
client = OpenAI()
```

### 重复追踪

**问题**：同一条追踪出现多次

**解决方案**：
```python
# 确保检测器只调用一次
from openinference.instrumentation.openai import OpenAIInstrumentor

# 检查是否已检测
if not OpenAIInstrumentor().is_instrumented:
    OpenAIInstrumentor().instrument(tracer_provider=tracer_provider)
```

## 评估问题

### 评估器返回 None

**错误**：`AttributeError: 'NoneType' object has no attribute`

**解决方案**：
```python
from phoenix.evals import OpenAIModel, llm_classify

# 确保模型正确配置
eval_model = OpenAIModel(
    model="gpt-4o",
    api_key=os.environ.get("OPENAI_API_KEY")  # 显式指定 key
)

# 添加错误处理
try:
    result = llm_classify(
        model=eval_model,
        template=template,
        input=input_text,
        output=output_text,
        rails=["good", "bad"]
    )
except Exception as e:
    print(f"评估失败：{e}")
    result = None
```

### 评估期间被限流

**错误**：`RateLimitError: Rate limit exceeded`

**解决方案**：
```python
from phoenix.evals import run_evals
import time

# 降低并发
eval_results = run_evals(
    dataframe=spans_df,
    evaluators=[evaluator],
    concurrency=2  # 较低的并发
)

# 或添加重试逻辑
from tenacity import retry, wait_exponential

@retry(wait=wait_exponential(multiplier=1, min=4, max=60))
def evaluate_with_retry(input_text, output_text):
    return evaluator.evaluate(input_text, output_text)
```

### 评估结果未记录

**问题**：评估完成但没有出现在 Phoenix 中

**解决方案**：
```python
from phoenix import Client

client = Client()

# 确保结果正确记录
eval_results = run_evals(
    dataframe=spans_df,
    evaluators=[evaluator]
)

# 显式记录评估
client.log_evaluations(
    project_name="my-app",
    evaluations=eval_results
)
```

## 客户端问题

### 连接被拒绝

**错误**：`ConnectionRefusedError: [Errno 111] Connection refused`

**解决方案**：
```python
from phoenix import Client

# 验证 Phoenix 正在运行
import requests
try:
    response = requests.get("http://localhost:6006/healthz")
    print(f"Phoenix 状态：{response.status_code}")
except:
    print("Phoenix 未运行")

# 使用正确的端点
client = Client(endpoint="http://localhost:6006")  # 客户端不需要 /v1
```

### 认证失败

**错误**：`401 Unauthorized`

**解决方案**：
```python
from phoenix import Client

# 如果启用了认证，提供 API key
client = Client(
    endpoint="http://localhost:6006",
    api_key="your-api-key"  # 或使用 headers
)

# 或设置环境变量
import os
os.environ["PHOENIX_API_KEY"] = "your-api-key"
client = Client()
```

### 超时错误

**错误**：`TimeoutError: Connection timed out`

**解决方案**：
```python
from phoenix import Client

# 增加超时时间
client = Client(
    endpoint="http://localhost:6006",
    timeout=60  # 秒
)

# 对于大型查询，使用分页
spans_df = client.get_spans_dataframe(
    project_name="my-app",
    limit=100,  # 较小的批次
    offset=0
)
```

## 数据库问题

### PostgreSQL 连接问题

**错误**：`psycopg2.OperationalError: FATAL: password authentication failed`

**解决方案**：
```bash
# 验证凭据
psql "postgresql://user:pass@host:5432/phoenix"

# 检查数据库是否存在
psql -h host -U user -c "SELECT datname FROM pg_database"

# 确保正确的 URL 格式
export PHOENIX_SQL_DATABASE_URL="postgresql://user:pass@host:5432/phoenix"
```

### 迁移错误

**错误**：`alembic.util.exc.CommandError: Can't locate revision`

**解决方案**：
```bash
# 重置迁移（警告：数据丢失）
# 仅用于开发环境
rm -rf $PHOENIX_WORKING_DIR/phoenix.db

# 重启 Phoenix - 将创建新的数据库
phoenix serve
```

### SQLite 锁定错误

**错误**：`sqlite3.OperationalError: database is locked`

**解决方案**：
```python
# 确保只有一个 Phoenix 实例
# 终止其他 Phoenix 进程
pkill -f "phoenix serve"

# 或使用 PostgreSQL 进行并发访问
export PHOENIX_SQL_DATABASE_URL="postgresql://..."
```

## UI 问题

### UI 不加载

**问题**：Phoenix 服务器运行但 UI 空白

**解决方案**：
```bash
# 检查静态文件是否被服务
curl http://localhost:6006/

# 验证服务器日志
phoenix serve --log-level debug

# 清除浏览器缓存并尝试隐身模式
```

### 图表不渲染

**问题**：仪表板显示但图表为空

**解决方案**：
```python
# 验证数据存在
from phoenix import Client
client = Client()

spans = client.get_spans_dataframe(project_name="my-app")
print(f"找到 {len(spans)} 个 span")

# 检查项目名称是否匹配
projects = client.list_projects()
print(f"可用项目：{[p.name for p in projects]}")
```

## 性能问题

### 查询性能慢

**问题**：获取 span 时间过长

**解决方案**：
```python
# 使用过滤器减少数据
spans_df = client.get_spans_dataframe(
    project_name="my-app",
    filter_condition="span_kind == 'LLM'",  # 过滤
    limit=1000,  # 限制结果
    start_time=datetime.now() - timedelta(days=1)  # 时间范围
)
```

### 内存使用高

**问题**：Phoenix 使用过多内存

**解决方案**：
```bash
# 对于生产环境，使用 PostgreSQL 而不是 SQLite
export PHOENIX_SQL_DATABASE_URL="postgresql://..."

# 设置数据保留
export PHOENIX_TRACE_RETENTION_DAYS=30

# 或手动清理旧数据
```

### 追踪摄入慢

**问题**：追踪显示需要很长时间

**解决方案**：
```python
# 检查批量插入器是否积压
# 在 Phoenix 日志中查找警告

# 减少追踪量
from phoenix.otel import register

tracer_provider = register(
    project_name="my-app",
    # 采样追踪
    sampler=TraceIdRatioBased(0.1)  # 10% 采样
)
```

## 调试技巧

### 启用调试日志

```python
import logging

# Phoenix 调试日志
logging.getLogger("phoenix").setLevel(logging.DEBUG)

# OpenTelemetry 调试日志
logging.getLogger("opentelemetry").setLevel(logging.DEBUG)
```

### 验证配置

```python
import os

print("Phoenix 配置：")
print(f"  PHOENIX_PORT：{os.environ.get('PHOENIX_PORT', '6006')}")
print(f"  PHOENIX_HOST：{os.environ.get('PHOENIX_HOST', '127.0.0.1')}")
print(f"  PHOENIX_SQL_DATABASE_URL：{'已设置' if os.environ.get('PHOENIX_SQL_DATABASE_URL') else '未设置'}")
print(f"  PHOENIX_ENABLE_AUTH：{os.environ.get('PHOENIX_ENABLE_AUTH', 'false')}")
```

### 测试基本连接

```python
import requests

# 测试 Phoenix 服务器
try:
    r = requests.get("http://localhost:6006/healthz")
    print(f"健康检查：{r.status_code}")
except Exception as e:
    print(f"连接失败：{e}")

# 测试 OTLP 端点
try:
    r = requests.post("http://localhost:6006/v1/traces", json={})
    print(f"OTLP 端点：{r.status_code}")
except Exception as e:
    print(f"OTLP 失败：{e}")
```

## 获取帮助

1. **文档**：https://docs.arize.com/phoenix
2. **GitHub Issues**：https://github.com/Arize-ai/phoenix/issues
3. **Discord**：https://discord.gg/arize
4. **Stack Overflow**：标签 `arize-phoenix`

### 报告问题

请包含：
- Phoenix 版本：`pip show arize-phoenix`
- Python 版本：`python --version`
- 完整的错误堆栈跟踪
- 最小可复现代码
- 环境（本地、Docker、Kubernetes）
- 数据库类型（SQLite/PostgreSQL）
