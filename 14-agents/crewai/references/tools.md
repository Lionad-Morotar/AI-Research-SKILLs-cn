# CrewAI 工具指南

## 内置工具

安装工具包：

```bash
pip install 'crewai[tools]'
```

### 搜索工具

```python
from crewai_tools import (
    SerperDevTool,         # 通过 Serper 的 Google 搜索
    TavilySearchTool,      # Tavily 搜索 API
    BraveSearchTool,       # Brave 搜索
    EXASearchTool,         # EXA 语义搜索
)

# Serper（需要 SERPER_API_KEY）
search = SerperDevTool()

# Tavily（需要 TAVILY_API_KEY）
search = TavilySearchTool()

# 在智能体中使用
researcher = Agent(
    role="Researcher",
    goal="查找信息",
    tools=[SerperDevTool()]
)
```

### 网页抓取工具

```python
from crewai_tools import (
    ScrapeWebsiteTool,           # 基本抓取
    FirecrawlScrapeWebsiteTool,  # Firecrawl API
    SeleniumScrapingTool,        # 浏览器自动化
    SpiderTool,                  # Spider.cloud
)

# 基本抓取
scraper = ScrapeWebsiteTool()

# Firecrawl（需要 FIRECRAWL_API_KEY）
scraper = FirecrawlScrapeWebsiteTool()

# Selenium（需要 chromedriver）
scraper = SeleniumScrapingTool()

agent = Agent(
    role="Web Analyst",
    goal="提取网页内容",
    tools=[ScrapeWebsiteTool()]
)
```

### 文件工具

```python
from crewai_tools import (
    FileReadTool,           # 读取任何文件
    FileWriterTool,         # 写入文件
    DirectoryReadTool,      # 列出目录内容
    DirectorySearchTool,    # 在目录中搜索
)

# 读取文件
file_reader = FileReadTool(file_path="./data")  # 限制到目录

# 写入文件
file_writer = FileWriterTool()

agent = Agent(
    role="File Manager",
    tools=[FileReadTool(), FileWriterTool()]
)
```

### 文档工具

```python
from crewai_tools import (
    PDFSearchTool,          # 搜索 PDF 内容
    DOCXSearchTool,         # 搜索 Word 文档
    TXTSearchTool,          # 搜索文本文件
    CSVSearchTool,          # 搜索 CSV 文件
    JSONSearchTool,         # 搜索 JSON 文件
    XMLSearchTool,          # 搜索 XML 文件
    MDXSearchTool,          # 搜索 MDX 文件
)

# PDF 搜索（使用嵌入）
pdf_tool = PDFSearchTool(pdf="./documents/report.pdf")

# CSV 搜索
csv_tool = CSVSearchTool(csv="./data/sales.csv")

agent = Agent(
    role="Document Analyst",
    tools=[PDFSearchTool(), CSVSearchTool()]
)
```

### 数据库工具

```python
from crewai_tools import (
    MySQLSearchTool,              # MySQL 查询
    PostgreSQLTool,               # PostgreSQL
    MongoDBVectorSearchTool,      # MongoDB 向量搜索
    QdrantVectorSearchTool,       # Qdrant 向量数据库
    WeaviateVectorSearchTool,     # Weaviate
)

# MySQL
mysql_tool = MySQLSearchTool(
    host="localhost",
    port=3306,
    database="mydb",
    user="user",
    password="pass"
)

# Qdrant
qdrant_tool = QdrantVectorSearchTool(
    url="http://localhost:6333",
    collection_name="my_collection"
)
```

### AI 服务工具

```python
from crewai_tools import (
    DallETool,              # DALL-E 图像生成
    VisionTool,             # 图像分析
    OCRTool,                # 从图像提取文本
)

# DALL-E（需要 OPENAI_API_KEY）
dalle = DallETool()

# Vision (GPT-4V)
vision = VisionTool()

agent = Agent(
    role="Visual Designer",
    tools=[DallETool(), VisionTool()]
)
```

### 代码工具

```python
from crewai_tools import (
    CodeDocsSearchTool,     # 搜索代码文档
    GithubSearchTool,       # 搜索 GitHub 仓库
    CodeInterpreterTool,    # 执行 Python 代码
)

# 代码文档搜索
code_docs = CodeDocsSearchTool(docs_url="https://docs.python.org")

# GitHub 搜索（需要 GITHUB_TOKEN）
github = GithubSearchTool(
    repo="owner/repo",
    content_types=["code", "issue"]
)

# 代码解释器（沙箱）
interpreter = CodeInterpreterTool()
```

### 云平台工具

```python
from crewai_tools import (
    BedrockInvokeAgentTool,     # AWS Bedrock
    DatabricksQueryTool,        # Databricks
    S3ReaderTool,               # AWS S3
    SnowflakeTool,              # Snowflake
)

# AWS Bedrock
bedrock = BedrockInvokeAgentTool(
    agent_id="your-agent-id",
    agent_alias_id="alias-id"
)

# Databricks
databricks = DatabricksQueryTool(
    host="your-workspace.databricks.com",
    token="your-token"
)
```

### 集成工具

```python
from crewai_tools import (
    MCPServerAdapter,       # MCP 协议
    ComposioTool,           # Composio 集成
    ZapierActionTool,       # Zapier 自动化
)

# MCP Server
mcp = MCPServerAdapter(
    server_url="http://localhost:8080",
    tool_names=["tool1", "tool2"]
)

# Composio（需要 COMPOSIO_API_KEY）
composio = ComposioTool()
```

## 自定义工具

### 基本自定义工具

```python
from crewai.tools import BaseTool
from pydantic import Field

class WeatherTool(BaseTool):
    name: str = "Weather Lookup"
    description: str = "获取城市当前天气。输入：城市名称"

    def _run(self, city: str) -> str:
        # 你的实现
        return f"{city} 的天气：72°F，晴朗"

# 使用自定义工具
agent = Agent(
    role="Weather Reporter",
    tools=[WeatherTool()]
)
```

### 带参数的工具

```python
from crewai.tools import BaseTool
from pydantic import Field
from typing import Optional

class APITool(BaseTool):
    name: str = "API Client"
    description: str = "发出 API 请求"

    # 工具配置
    api_key: str = Field(default="")
    base_url: str = Field(default="https://api.example.com")

    def _run(self, endpoint: str, method: str = "GET") -> str:
        import requests

        url = f"{self.base_url}/{endpoint}"
        headers = {"Authorization": f"Bearer {self.api_key}"}

        response = requests.request(method, url, headers=headers)
        return response.json()

# 配置工具
api_tool = APITool(api_key="your-key", base_url="https://api.example.com")
```

### 带验证的工具

```python
from crewai.tools import BaseTool
from pydantic import Field, field_validator

class CalculatorTool(BaseTool):
    name: str = "Calculator"
    description: str = "执行数学计算。输入：表达式（如 '2 + 2'）"

    allowed_operators: list = Field(default=["+", "-", "*", "/", "**"])

    @field_validator("allowed_operators")
    def validate_operators(cls, v):
        valid = ["+", "-", "*", "/", "**", "%", "//"]
        for op in v:
            if op not in valid:
                raise ValueError(f"无效运算符: {op}")
        return v

    def _run(self, expression: str) -> str:
        try:
            # 带安全检查的简单 eval
            for char in expression:
                if char.isalpha():
                    return "错误：不允许字母"
            result = eval(expression)
            return f"结果: {result}"
        except Exception as e:
            return f"错误: {str(e)}"
```

### 异步工具

```python
from crewai.tools import BaseTool
import aiohttp

class AsyncAPITool(BaseTool):
    name: str = "Async API"
    description: str = "发出异步 API 请求"

    async def _arun(self, url: str) -> str:
        async with aiohttp.ClientSession() as session:
            async with session.get(url) as response:
                return await response.text()

    def _run(self, url: str) -> str:
        import asyncio
        return asyncio.run(self._arun(url))
```

## 工具配置

### 缓存

```python
from crewai_tools import SerperDevTool

# 启用缓存（默认）
search = SerperDevTool(cache=True)

# 对实时数据禁用
search = SerperDevTool(cache=False)
```

### 错误处理

```python
class RobustTool(BaseTool):
    name: str = "Robust Tool"
    description: str = "带错误处理的工具"

    max_retries: int = 3

    def _run(self, query: str) -> str:
        for attempt in range(self.max_retries):
            try:
                return self._execute(query)
            except Exception as e:
                if attempt == self.max_retries - 1:
                    return f"{self.max_retries} 次尝试后失败: {str(e)}"
                continue
```

### 每个智能体的工具限制

```python
# 推荐：每个智能体 3-5 个工具
researcher = Agent(
    role="Researcher",
    goal="查找信息",
    tools=[
        SerperDevTool(),        # 搜索
        ScrapeWebsiteTool(),    # 抓取
        PDFSearchTool(),        # PDF 搜索
    ],
    max_iter=15                 # 限制迭代次数
)
```

## MCP（模型上下文协议）

### 使用 MCP 服务器

```python
from crewai_tools import MCPServerAdapter

# 连接到 MCP 服务器
mcp_adapter = MCPServerAdapter(
    server_url="http://localhost:8080",
    tool_names=["search", "calculate", "translate"]
)

# 从 MCP 获取工具
mcp_tools = mcp_adapter.get_tools()

agent = Agent(
    role="MCP User",
    tools=mcp_tools
)
```

### MCP 工具发现

```python
# 列出可用工具
tools = mcp_adapter.list_tools()
for tool in tools:
    print(f"{tool.name}: {tool.description}")

# 获取特定工具
selected_tools = mcp_adapter.get_tools(tool_names=["search", "translate"])
```

## 工具最佳实践

1. **单一职责** - 每个工具应该只做好一件事
2. **清晰描述** - 智能体使用描述来选择工具
3. **输入验证** - 在处理前验证输入
4. **错误消息** - 返回有用的错误消息
5. **每个智能体限制** - 专注智能体最多 3-5 个工具
6. **适当时缓存** - 对昂贵操作启用缓存
7. **超时处理** - 为外部 API 调用添加超时
8. **彻底测试** - 独立单元测试工具

## 工具类别参考

| 类别 | 工具 | 使用场景 |
|----------|-------|----------|
| **搜索** | Serper, Tavily, Brave, EXA | 网页搜索、信息检索 |
| **抓取** | ScrapeWebsite, Firecrawl, Selenium | 提取网页内容 |
| **文件** | FileRead, FileWrite, DirectoryRead | 本地文件操作 |
| **文档** | PDF, DOCX, CSV, JSON, XML | 文档解析 |
| **数据库** | MySQL, PostgreSQL, MongoDB, Qdrant | 数据存储查询 |
| **AI 服务** | DALL-E, Vision, OCR | AI 驱动工具 |
| **代码** | CodeDocs, GitHub, CodeInterpreter | 开发工具 |
| **云** | Bedrock, Databricks, S3, Snowflake | 云平台集成 |
| **集成** | MCP, Composio, Zapier | 第三方集成 |
