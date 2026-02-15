# CrewAI 故障排除指南

## 安装问题

### 缺少依赖

**错误**：`ModuleNotFoundError: No module named 'crewai_tools'`

**修复**：
```bash
pip install 'crewai[tools]'
```

### Python 版本

**错误**：`Python version not supported`

**修复**：CrewAI 需要 Python 3.10-3.13：
```bash
python --version  # 检查当前版本

# 使用 pyenv 切换
pyenv install 3.11
pyenv local 3.11
```

### UV 包管理器

**错误**：Poetry 相关错误

**修复**：CrewAI 已从 Poetry 迁移到 UV：
```bash
crewai update

# 或手动安装 UV
pip install uv
```

## 智能体问题

### 智能体陷入循环

**问题**：智能体持续迭代而不完成。

**解决方案**：

1. **设置最大迭代次数**：
```python
agent = Agent(
    role="...",
    max_iter=10,  # 限制迭代次数
    max_rpm=5     # 速率限制
)
```

2. **更清晰的任务描述**：
```python
task = Task(
    description="研究 AI 趋势。返回恰好 5 个要点。",
    expected_output="5 个要点的列表，仅此而已。"
)
```

3. **启用详细模式调试**：
```python
agent = Agent(role="...", verbose=True)
```

### 智能体未使用工具

**问题**：智能体忽略可用工具。

**解决方案**：

1. **更好的工具描述**：
```python
class MyTool(BaseTool):
    name: str = "Calculator"
    description: str = "使用此工具执行数学计算。输入：数学表达式如 '2+2'"
```

2. **在目标/背景中包含工具**：
```python
agent = Agent(
    role="Data Analyst",
    goal="使用 Calculator 工具计算指标",
    backstory="你擅长使用计算工具。"
)
```

3. **限制工具**（最多 3-5 个）：
```python
agent = Agent(
    role="...",
    tools=[tool1, tool2, tool3]  # 不要用工具过载
)
```

### 智能体使用错误工具

**问题**：智能体为任务选择了不正确的工具。

**修复**：使描述更清晰：
```python
search_tool = SerperDevTool()
search_tool.description = "搜索网络获取当前新闻和信息。用于近期事件。"

pdf_tool = PDFSearchTool()
pdf_tool.description = "在 PDF 文档中搜索。用于文档特定查询。"
```

## 任务问题

### 任务未接收上下文

**问题**：任务不使用上一个任务的输出。

**修复**：显式传递上下文：
```python
task1 = Task(
    description="研究 AI 趋势",
    expected_output="趋势列表",
    agent=researcher
)

task2 = Task(
    description="撰写研究发现",
    expected_output="博客文章",
    agent=writer,
    context=[task1]  # 必须显式引用
)
```

### 输出不匹配预期

**问题**：任务输出不匹配 expected_output 格式。

**解决方案**：

1. **在 expected_output 中具体说明**：
```python
task = Task(
    description="...",
    expected_output="""
    一个 JSON 对象，包含：
    - 'title': 字符串
    - 'points': 5 个字符串的数组
    - 'summary': 100 字以内的字符串
    """
)
```

2. **使用 output_pydantic 获得结构**：
```python
from pydantic import BaseModel

class Report(BaseModel):
    title: str
    points: list[str]
    summary: str

task = Task(
    description="...",
    expected_output="结构化报告",
    output_pydantic=Report
)
```

### 任务超时

**问题**：任务耗时太长。

**修复**：设置超时和限制：
```python
agent = Agent(
    role="...",
    max_iter=15,
    max_rpm=10
)

crew = Crew(
    agents=[agent],
    tasks=[task],
    max_rpm=20  # Crew 级别限制
)
```

## Crew 问题

### CUDA/内存错误

**问题**：本地模型内存不足。

**修复**：使用云端 LLM 或更小的模型：
```python
from crewai import LLM

# 使用云端 API 而非本地
llm = LLM(model="gpt-4o")

# 或更小的本地模型
llm = LLM(model="ollama/llama3.1:7b")

agent = Agent(role="...", llm=llm)
```

### 速率限制

**问题**：API 速率限制错误。

**修复**：配置速率限制：
```python
agent = Agent(
    role="...",
    max_rpm=5  # 每分钟 5 个请求
)

crew = Crew(
    agents=[agent1, agent2],
    max_rpm=10  # Crew 总限制
)
```

### 内存错误

**问题**：内存存储问题。

**修复**：设置存储目录：
```python
import os
os.environ["CREWAI_STORAGE_DIR"] = "./my_storage"

# 或禁用内存
crew = Crew(
    agents=[...],
    tasks=[...],
    memory=False
)
```

## Flow 问题

### 状态未持久化

**问题**：Flow 状态在方法之间重置。

**修复**：正确使用 self.state：
```python
class MyFlow(Flow[MyState]):
    @start()
    def init(self):
        self.state.data = "initialized"  # 正确
        return {}

    @listen(init)
    def process(self):
        print(self.state.data)  # "initialized"
```

### 路由器未触发监听器

**问题**：路由器返回字符串但监听器未触发。

**修复**：完全匹配名称：
```python
@router(analyze)
def decide(self):
    return "high_confidence"  # 必须完全匹配

@listen("high_confidence")  # 匹配路由器返回值
def handle_high(self):
    pass
```

### 多个启动方法

**问题**：对多个 @start 方法感到困惑。

**注意**：多个启动方法并行运行：
```python
@start()
def start_a(self):
    return "A"

@start()
def start_b(self):  # 与 start_a 并行运行
    return "B"

@listen(and_(start_a, start_b))
def after_both(self):  # 等待两者
    pass
```

## 工具问题

### 工具未找到

**错误**：`Tool 'X' not found`

**修复**：验证工具安装：
```python
# 检查可用工具
from crewai_tools import *

# 安装特定工具
pip install 'crewai[tools]'

# 某些工具需要额外依赖
pip install 'crewai-tools[selenium]'
pip install 'crewai-tools[firecrawl]'
```

### API Key 缺失

**错误**：`API key not found`

**修复**：设置环境变量：
```bash
# .env 文件
OPENAI_API_KEY=sk-...
SERPER_API_KEY=...
TAVILY_API_KEY=...
```

```python
# 或在代码中
import os
os.environ["SERPER_API_KEY"] = "your-key"

from crewai_tools import SerperDevTool
search = SerperDevTool()
```

### 工具返回错误

**问题**：工具持续失败。

**修复**：独立测试工具：
```python
from crewai_tools import SerperDevTool

# 直接测试工具
tool = SerperDevTool()
result = tool._run("test query")
print(result)  # 检查输出

# 添加错误处理
class SafeTool(BaseTool):
    def _run(self, query: str) -> str:
        try:
            return actual_operation(query)
        except Exception as e:
            return f"错误: {str(e)}"
```

## 性能问题

### 执行缓慢

**问题**：Crew 耗时太长。

**解决方案**：

1. **使用更快的模型**：
```python
llm = LLM(model="gpt-4o-mini")  # 比 gpt-4o 更快
```

2. **减少迭代**：
```python
agent = Agent(role="...", max_iter=10)
```

3. **启用缓存**：
```python
crew = Crew(
    agents=[...],
    cache=True  # 缓存工具结果
)
```

4. **并行任务**（如可能）：
```python
task1 = Task(..., async_execution=True)
task2 = Task(..., async_execution=True)
```

### 高 Token 使用

**问题**：API 成本过高。

**解决方案**：

1. **使用更小的上下文**：
```python
task = Task(
    description="对 X 进行简要研究",  # 保持描述简短
    expected_output="3 个要点"    # 限制输出
)
```

2. **在生产中禁用详细模式**：
```python
agent = Agent(role="...", verbose=False)
crew = Crew(agents=[...], verbose=False)
```

3. **使用更便宜的模型**：
```python
llm = LLM(model="gpt-4o-mini")  # 比 gpt-4o 便宜
```

## 调试技巧

### 启用详细输出

```python
agent = Agent(role="...", verbose=True)
crew = Crew(agents=[...], verbose=True)
```

### 检查 Crew 输出

```python
result = crew.kickoff(inputs={"topic": "AI"})

# 检查所有输出
print(result.raw)            # 最终输出
print(result.tasks_output)   # 所有任务输出
print(result.token_usage)    # Token 消耗

# 检查单个任务
for task_output in result.tasks_output:
    print(f"任务: {task_output.description}")
    print(f"输出: {task_output.raw}")
    print(f"智能体: {task_output.agent}")
```

### 单独测试智能体

```python
# 测试单个智能体
agent = Agent(role="Researcher", goal="...", verbose=True)

task = Task(
    description="简单测试任务",
    expected_output="测试输出",
    agent=agent
)

crew = Crew(agents=[agent], tasks=[task], verbose=True)
result = crew.kickoff()
```

### 日志

```python
import logging

# 启用 CrewAI 日志
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger("crewai")
logger.setLevel(logging.DEBUG)
```

## 获取帮助

1. **文档**：https://docs.crewai.com
2. **GitHub Issues**：https://github.com/crewAIInc/crewAI/issues
3. **Discord**：https://discord.gg/crewai
4. **示例**：https://github.com/crewAIInc/crewAI-examples

### 报告问题

请包含：
- CrewAI 版本：`pip show crewai`
- Python 版本：`python --version`
- 完整错误回溯
- 最小可复现代码
- 预期 vs 实际行为
