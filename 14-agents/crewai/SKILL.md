---
name: crewai-multi-agent
description: 用于自主 AI 协作的多智能体编排框架。适用于构建专业智能体团队协作处理复杂任务、需要基于角色的智能体协作与记忆功能，或需要顺序/层级执行的生产级工作流。不依赖 LangChain，实现精简高效的执行。
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [Agents, CrewAI, Multi-Agent, Orchestration, Collaboration, Role-Based, Autonomous, Workflows, Memory, Production]
dependencies: [crewai>=1.2.0, crewai-tools>=1.2.0]
---

# CrewAI - 多智能体编排框架

构建自主 AI 智能体团队，协作解决复杂任务。

## 何时使用 CrewAI

**在以下场景使用 CrewAI：**
- 构建具有专业角色的多智能体系统
- 需要智能体之间的自主协作
- 需要基于角色的任务分配（研究员、撰稿人、分析师）
- 需要顺序或层级流程执行
- 构建具有记忆和可观测性的生产级工作流
- 需要比 LangChain/LangGraph 更简单的配置

**核心特性：**
- **独立运行**：不依赖 LangChain，占用空间小
- **基于角色**：智能体具有角色、目标和背景故事
- **双范式**：Crews（自主）+ Flows（事件驱动）
- **50+ 工具**：网页抓取、搜索、数据库、AI 服务
- **记忆系统**：短期记忆、长期记忆和实体记忆
- **生产就绪**：链路追踪、企业级功能

**替代方案：**
- **LangChain**：通用大语言模型应用、RAG 管道
- **LangGraph**：具有循环的复杂有状态工作流
- **AutoGen**：微软生态系统、多智能体对话
- **LlamaIndex**：文档问答、知识检索

## 快速开始

### 安装

```bash
# 核心框架
pip install crewai

# 包含 50+ 内置工具
pip install 'crewai[tools]'
```

### 使用 CLI 创建项目

```bash
# 创建新的 crew 项目
crewai create crew my_project
cd my_project

# 安装依赖
crewai install

# 运行 crew
crewai run
```

### 简单 crew（纯代码）

```python
from crewai import Agent, Task, Crew, Process

# 1. 定义智能体
researcher = Agent(
    role="Senior Research Analyst",
    goal="Discover cutting-edge developments in AI",
    backstory="You are an expert analyst with a keen eye for emerging trends.",
    verbose=True
)

writer = Agent(
    role="Technical Writer",
    goal="Create clear, engaging content about technical topics",
    backstory="You excel at explaining complex concepts to general audiences.",
    verbose=True
)

# 2. 定义任务
research_task = Task(
    description="Research the latest developments in {topic}. Find 5 key trends.",
    expected_output="A detailed report with 5 bullet points on key trends.",
    agent=researcher
)

write_task = Task(
    description="Write a blog post based on the research findings.",
    expected_output="A 500-word blog post in markdown format.",
    agent=writer,
    context=[research_task]  # 使用研究输出
)

# 3. 创建并运行 crew
crew = Crew(
    agents=[researcher, writer],
    tasks=[research_task, write_task],
    process=Process.sequential,  # 任务按顺序执行
    verbose=True
)

# 4. 执行
result = crew.kickoff(inputs={"topic": "AI Agents"})
print(result.raw)
```

## 核心概念

### Agents - 自主工作者

```python
from crewai import Agent

agent = Agent(
    role="Data Scientist",                    # 职位/角色
    goal="Analyze data to find insights",     # 目标
    backstory="PhD in statistics...",         # 背景上下文
    llm="gpt-4o",                             # 使用的大语言模型
    tools=[],                                 # 可用工具
    memory=True,                              # 启用记忆
    verbose=True,                             # 显示推理过程
    allow_delegation=True,                    # 可以委托给他人
    max_iter=15,                              # 最大推理迭代次数
    max_rpm=10                                # 速率限制
)
```

### Tasks - 工作单元

```python
from crewai import Task

task = Task(
    description="Analyze the sales data for Q4 2024. {context}",
    expected_output="A summary report with key metrics and trends.",
    agent=analyst,                            # 分配的智能体
    context=[previous_task],                  # 来自其他任务的输入
    output_file="report.md",                  # 保存到文件
    async_execution=False,                    # 同步执行
    human_input=False                         # 无需人工审批
)
```

### Crews - 智能体团队

```python
from crewai import Crew, Process

crew = Crew(
    agents=[researcher, writer, editor],      # 团队成员
    tasks=[research, write, edit],            # 要完成的任务
    process=Process.sequential,               # 或 Process.hierarchical
    verbose=True,
    memory=True,                              # 启用团队记忆
    cache=True,                               # 缓存工具结果
    max_rpm=10,                               # 速率限制
    share_crew=False                          # 遥测数据选择加入
)

# 使用输入执行
result = crew.kickoff(inputs={"topic": "AI trends"})

# 访问结果
print(result.raw)                             # 最终输出
print(result.tasks_output)                    # 所有任务输出
print(result.token_usage)                     # Token 消耗
```

## 流程类型

### Sequential（顺序，默认）

任务按顺序执行，每个智能体完成自己的任务后再进行下一个：

```python
crew = Crew(
    agents=[researcher, writer],
    tasks=[research_task, write_task],
    process=Process.sequential  # 任务 1 → 任务 2 → 任务 3
)
```

### Hierarchical（层级）

自动创建一个管理智能体来委托和协调：

```python
crew = Crew(
    agents=[researcher, writer, analyst],
    tasks=[research_task, write_task, analyze_task],
    process=Process.hierarchical,  # 管理者委托任务
    manager_llm="gpt-4o"           # 管理者使用的大语言模型
)
```

## 使用工具

### 内置工具（50+）

```bash
pip install 'crewai[tools]'
```

```python
from crewai_tools import (
    SerperDevTool,           # 网页搜索
    ScrapeWebsiteTool,       # 网页抓取
    FileReadTool,            # 读取文件
    PDFSearchTool,           # 搜索 PDF
    WebsiteSearchTool,       # 搜索网站
    CodeDocsSearchTool,      # 搜索代码文档
    YoutubeVideoSearchTool,  # 搜索 YouTube
)

# 为智能体分配工具
researcher = Agent(
    role="Researcher",
    goal="Find accurate information",
    backstory="Expert at finding data online.",
    tools=[SerperDevTool(), ScrapeWebsiteTool()]
)
```

### 自定义工具

```python
from crewai.tools import BaseTool
from pydantic import Field

class CalculatorTool(BaseTool):
    name: str = "Calculator"
    description: str = "Performs mathematical calculations. Input: expression"

    def _run(self, expression: str) -> str:
        try:
            result = eval(expression)
            return f"Result: {result}"
        except Exception as e:
            return f"Error: {str(e)}"

# 使用自定义工具
agent = Agent(
    role="Analyst",
    goal="Perform calculations",
    tools=[CalculatorTool()]
)
```

## YAML 配置（推荐）

### 项目结构

```
my_project/
├── src/my_project/
│   ├── config/
│   │   ├── agents.yaml    # 智能体定义
│   │   └── tasks.yaml     # 任务定义
│   ├── crew.py            # Crew 组装
│   └── main.py            # 入口点
└── pyproject.toml
```

### agents.yaml

```yaml
researcher:
  role: "{topic} Senior Data Researcher"
  goal: "Uncover cutting-edge developments in {topic}"
  backstory: >
    You're a seasoned researcher with a knack for uncovering
    the latest developments in {topic}. Known for your ability
    to find relevant information and present it clearly.

reporting_analyst:
  role: "Reporting Analyst"
  goal: "Create detailed reports based on research data"
  backstory: >
    You're a meticulous analyst who transforms raw data into
    actionable insights through well-structured reports.
```

### tasks.yaml

```yaml
research_task:
  description: >
    Conduct thorough research about {topic}.
    Find the most relevant information for {year}.
  expected_output: >
    A list with 10 bullet points of the most relevant
    information about {topic}.
  agent: researcher

reporting_task:
  description: >
    Review the research and create a comprehensive report.
    Focus on key findings and recommendations.
  expected_output: >
    A detailed report in markdown format with executive
    summary, findings, and recommendations.
  agent: reporting_analyst
  output_file: report.md
```

### crew.py

```python
from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task
from crewai_tools import SerperDevTool

@CrewBase
class MyProjectCrew:
    """My Project crew"""

    @agent
    def researcher(self) -> Agent:
        return Agent(
            config=self.agents_config['researcher'],
            tools=[SerperDevTool()],
            verbose=True
        )

    @agent
    def reporting_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config['reporting_analyst'],
            verbose=True
        )

    @task
    def research_task(self) -> Task:
        return Task(config=self.tasks_config['research_task'])

    @task
    def reporting_task(self) -> Task:
        return Task(
            config=self.tasks_config['reporting_task'],
            output_file='report.md'
        )

    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True
        )
```

### main.py

```python
from my_project.crew import MyProjectCrew

def run():
    inputs = {
        'topic': 'AI Agents',
        'year': 2025
    }
    MyProjectCrew().crew().kickoff(inputs=inputs)

if __name__ == "__main__":
    run()
```

## Flows - 事件驱动编排

对于具有条件逻辑的复杂工作流，使用 Flows：

```python
from crewai.flow.flow import Flow, listen, start, router
from pydantic import BaseModel

class MyState(BaseModel):
    confidence: float = 0.0

class MyFlow(Flow[MyState]):
    @start()
    def gather_data(self):
        return {"data": "collected"}

    @listen(gather_data)
    def analyze(self, data):
        self.state.confidence = 0.85
        return analysis_crew.kickoff(inputs=data)

    @router(analyze)
    def decide(self):
        return "high" if self.state.confidence > 0.8 else "low"

    @listen("high")
    def generate_report(self):
        return report_crew.kickoff()

# 运行 flow
flow = MyFlow()
result = flow.kickoff()
```

详见 [Flows 指南](references/flows.md) 获取完整文档。

## 记忆系统

```python
# 启用所有记忆类型
crew = Crew(
    agents=[researcher],
    tasks=[research_task],
    memory=True,           # 启用记忆
    embedder={             # 自定义嵌入
        "provider": "openai",
        "config": {"model": "text-embedding-3-small"}
    }
)
```

**记忆类型**：短期记忆（ChromaDB）、长期记忆（SQLite）、实体记忆（ChromaDB）

## 大语言模型提供商

```python
from crewai import LLM

llm = LLM(model="gpt-4o")                              # OpenAI（默认）
llm = LLM(model="claude-sonnet-4-5-20250929")                       # Anthropic
llm = LLM(model="ollama/llama3.1", base_url="http://localhost:11434")  # 本地
llm = LLM(model="azure/gpt-4o", base_url="https://...")              # Azure

agent = Agent(role="Analyst", goal="Analyze data", llm=llm)
```

## CrewAI 与替代方案对比

| 特性 | CrewAI | LangChain | LangGraph |
|---------|--------|-----------|-----------|
| **最适合** | 多智能体团队 | 通用大语言模型应用 | 有状态工作流 |
| **学习曲线** | 低 | 中等 | 较高 |
| **智能体范式** | 基于角色 | 基于工具 | 基于图 |
| **记忆** | 内置 | 基于插件 | 自定义 |

## 最佳实践

1. **清晰的角色** - 每个智能体应该有明确的专业领域
2. **YAML 配置** - 大型项目更好的组织方式
3. **启用记忆** - 改善跨任务的上下文
4. **设置 max_iter** - 防止无限循环（默认 15）
5. **限制工具** - 每个智能体最多 3-5 个工具
6. **速率限制** - 设置 max_rpm 避免 API 限制

## 常见问题

**智能体陷入循环：**
```python
agent = Agent(
    role="...",
    max_iter=10,           # 限制迭代次数
    max_rpm=5              # 速率限制
)
```

**任务未使用上下文：**
```python
task2 = Task(
    description="...",
    context=[task1],       # 显式传递上下文
    agent=writer
)
```

**记忆错误：**
```python
# 使用环境变量设置存储路径
import os
os.environ["CREWAI_STORAGE_DIR"] = "./my_storage"
```

## 参考资料

- **[Flows 指南](references/flows.md)** - 事件驱动工作流、状态管理
- **[工具指南](references/tools.md)** - 内置工具、自定义工具、MCP
- **[故障排除](references/troubleshooting.md)** - 常见问题、调试

## 资源

- **GitHub**: https://github.com/crewAIInc/crewAI (25k+ stars)
- **文档**: https://docs.crewai.com
- **工具**: https://github.com/crewAIInc/crewAI-tools
- **示例**: https://github.com/crewAIInc/crewAI-examples
- **版本**: 1.2.0+
- **许可证**: MIT
