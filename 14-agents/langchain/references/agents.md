# LangChain 智能体指南

使用 ReAct、工具调用和流式传输构建智能体的完整指南。

## 什么是智能体?

智能体将语言模型与工具结合，通过推理和行动来解决复杂任务：

1. **推理**：大语言模型决定要做什么
2. **行动**：根据推理执行工具
3. **观察**：接收工具结果
4. **循环**：重复直到任务完成

这就是 **ReAct 模式**（Reasoning + Acting，推理 + 行动）。

## 基本智能体创建

```python
from langchain.agents import create_agent
from langchain_anthropic import ChatAnthropic

# 定义工具
def calculator(expression: str) -> str:
    """Evaluate a math expression."""
    return str(eval(expression))

def search(query: str) -> str:
    """Search for information."""
    return f"Results for: {query}"

# 创建智能体
agent = create_agent(
    model=ChatAnthropic(model="claude-sonnet-4-5-20250929"),
    tools=[calculator, search],
    system_prompt="You are a helpful assistant. Use tools when needed."
)

# 运行智能体
result = agent.invoke({
    "messages": [{"role": "user", "content": "What is 25 * 17?"}]
})
print(result["messages"][-1].content)
```

## 智能体组件

### 1. 模型 - 推理引擎

```python
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic

# OpenAI
model = ChatOpenAI(model="gpt-4o", temperature=0)

# Anthropic（更适合复杂推理）
model = ChatAnthropic(model="claude-sonnet-4-5-20250929", temperature=0)

# 动态模型选择
def select_model(task_complexity: str):
    if task_complexity == "high":
        return ChatAnthropic(model="claude-sonnet-4-5-20250929")
    else:
        return ChatOpenAI(model="gpt-4o-mini")
```

### 2. 工具 - 智能体可以执行的操作

```python
from langchain.tools import tool

# 简单函数工具
@tool
def get_current_time() -> str:
    """Get the current time."""
    from datetime import datetime
    return datetime.now().strftime("%H:%M:%S")

# 带参数的工具
@tool
def fetch_weather(city: str, units: str = "fahrenheit") -> str:
    """Fetch weather for a city.

    Args:
        city: City name
        units: Temperature units (fahrenheit or celsius)
    """
    # Your weather API call here
    return f"Weather in {city}: 72°{units[0].upper()}"

# 带错误处理的工具
@tool
def risky_api_call(endpoint: str) -> str:
    """Call an external API that might fail."""
    try:
        response = requests.get(endpoint, timeout=5)
        return response.text
    except Exception as e:
        return f"Error calling API: {str(e)}"
```

### 3. 系统提示词 - 智能体行为

```python
# 通用助手
system_prompt = "You are a helpful assistant. Use tools when needed."

# 领域专家
system_prompt = """You are a financial analyst assistant.
- Use the calculator for precise calculations
- Search for recent financial data
- Provide data-driven recommendations
- Always cite your sources"""

# 受约束的智能体
system_prompt = """You are a customer support agent.
- Only use search_kb tool to find answers
- If answer not found, escalate to human
- Be concise and professional
- Never make up information"""
```

## 智能体类型

### 1. 工具调用智能体（推荐）

使用原生函数调用获得最佳性能：

```python
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain.prompts import ChatPromptTemplate

# 创建提示词
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant"),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"),
])

# 创建智能体
agent = create_tool_calling_agent(
    llm=model,
    tools=[calculator, search],
    prompt=prompt
)

# 包装在执行器中
agent_executor = AgentExecutor(
    agent=agent,
    tools=[calculator, search],
    verbose=True,
    max_iterations=5,
    handle_parsing_errors=True
)

# 运行
result = agent_executor.invoke({"input": "What is the weather in Paris?"})
```

### 2. ReAct 智能体（推理追踪）

展示逐步推理过程：

```python
from langchain.agents import create_react_agent

# ReAct 提示词展示思考过程
react_prompt = """Answer the following questions as best you can. You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought: {agent_scratchpad}"""

agent = create_react_agent(
    llm=model,
    tools=[calculator, search],
    prompt=ChatPromptTemplate.from_template(react_prompt)
)

# 运行并显示推理过程
result = agent_executor.invoke({"input": "What is 25 * 17 + 142?"})
```

### 3. 对话式智能体（带记忆）

记住对话历史：

```python
from langchain.agents import create_conversational_retrieval_agent
from langchain.memory import ConversationBufferMemory

# 添加记忆
memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True
)

# 对话式智能体
agent_executor = AgentExecutor(
    agent=agent,
    tools=[calculator, search],
    memory=memory,
    verbose=True
)

# 多轮对话
agent_executor.invoke({"input": "My name is Alice"})
agent_executor.invoke({"input": "What's my name?"})  # 记得 "Alice"
agent_executor.invoke({"input": "What is 25 * 17?"})
```

## 工具执行模式

### 并行工具执行

```python
# 智能体自动并行化独立调用
agent = create_tool_calling_agent(llm=model, tools=[get_weather, search])

# 这会并行调用 get_weather("Paris") 和 get_weather("London")
result = agent_executor.invoke({
    "input": "Compare weather in Paris and London"
})
```

### 顺序工具链

```python
# 智能体自动链接工具
@tool
def search_company(name: str) -> str:
    """Search for company information."""
    return f"Company ID: 12345, Industry: Tech"

@tool
def get_stock_price(company_id: str) -> str:
    """Get stock price for a company."""
    return f"${150.00}"

# 智能体会：search_company → get_stock_price
result = agent_executor.invoke({
    "input": "What is Apple's current stock price?"
})
```

### 条件工具使用

```python
# 智能体决定何时使用工具
@tool
def expensive_tool(query: str) -> str:
    """Use only when necessary - costs $0.10 per call."""
    return perform_expensive_operation(query)

# 智能体仅在需要时使用工具
result = agent_executor.invoke({
    "input": "What is 2+2?"  # 不会使用 expensive_tool
})
```

## 流式传输

### 流式传输智能体步骤

```python
# 流式传输中间步骤
for step in agent_executor.stream({"input": "Research quantum computing"}):
    if "actions" in step:
        action = step["actions"][0]
        print(f"Tool: {action.tool}, Input: {action.tool_input}")
    if "steps" in step:
        print(f"Observation: {step['steps'][0].observation}")
    if "output" in step:
        print(f"Final: {step['output']}")
```

### 流式传输大语言模型 Token

```python
from langchain.callbacks import StreamingStdOutCallbackHandler

# 流式传输模型响应
agent_executor = AgentExecutor(
    agent=agent,
    tools=[calculator],
    callbacks=[StreamingStdOutCallbackHandler()],
    verbose=True
)

result = agent_executor.invoke({"input": "Explain quantum computing"})
```

## 错误处理

### 工具错误处理

```python
@tool
def fallible_tool(query: str) -> str:
    """A tool that might fail."""
    try:
        result = risky_operation(query)
        return f"Success: {result}"
    except Exception as e:
        return f"Error: {str(e)}. Please try a different approach."

# 智能体适应错误
agent_executor = AgentExecutor(
    agent=agent,
    tools=[fallible_tool],
    handle_parsing_errors=True,  # 处理格式错误的工具调用
    max_iterations=5
)
```

### 超时处理

```python
from langchain.callbacks import TimeoutCallback

# 设置超时
agent_executor = AgentExecutor(
    agent=agent,
    tools=[slow_tool],
    callbacks=[TimeoutCallback(timeout=30)],  # 30 秒超时
    max_iterations=10
)
```

### 重试逻辑

```python
from langchain.callbacks import RetryCallback

# 失败时重试
agent_executor = AgentExecutor(
    agent=agent,
    tools=[unreliable_tool],
    callbacks=[RetryCallback(max_retries=3)],
    max_execution_time=60
)
```

## 高级模式

### 动态工具选择

```python
# 根据上下文选择工具
def get_tools_for_user(user_role: str):
    if user_role == "admin":
        return [search, calculator, database_query, delete_data]
    elif user_role == "analyst":
        return [search, calculator, database_query]
    else:
        return [search, calculator]

# 创建带基于角色工具的智能体
tools = get_tools_for_user(current_user.role)
agent = create_agent(model=model, tools=tools)
```

### 多步推理

```python
# 智能体规划多个步骤
system_prompt = """Break down complex tasks into steps:
1. Analyze the question
2. Determine required information
3. Use tools to gather data
4. Synthesize findings
5. Provide final answer"""

agent = create_agent(
    model=model,
    tools=[search, calculator, database],
    system_prompt=system_prompt
)

result = agent.invoke({
    "input": "Compare revenue growth of top 3 tech companies over 5 years"
})
```

### 智能体的结构化输出

```python
from langchain_core.pydantic_v1 import BaseModel, Field

class ResearchReport(BaseModel):
    summary: str = Field(description="Executive summary")
    findings: list[str] = Field(description="Key findings")
    sources: list[str] = Field(description="Source URLs")

# 智能体返回结构化输出
structured_agent = agent.with_structured_output(ResearchReport)
report = structured_agent.invoke({"input": "Research AI safety"})
print(report.summary, report.findings)
```

## 中间件与自定义

### 自定义智能体中间件

```python
from langchain.agents import AgentExecutor

def logging_middleware(agent_executor):
    """Log all agent actions."""
    original_invoke = agent_executor.invoke

    def wrapped_invoke(*args, **kwargs):
        print(f"Agent invoked with: {args[0]}")
        result = original_invoke(*args, **kwargs)
        print(f"Agent result: {result}")
        return result

    agent_executor.invoke = wrapped_invoke
    return agent_executor

# 应用中间件
agent_executor = logging_middleware(agent_executor)
```

### 自定义停止条件

```python
from langchain.agents import EarlyStoppingMethod

# 如果有信心则提前停止
agent_executor = AgentExecutor(
    agent=agent,
    tools=[search],
    early_stopping_method=EarlyStoppingMethod.GENERATE,  # 或 FORCE
    max_iterations=10
)
```

## 最佳实践

1. **使用工具调用智能体** - 最快最可靠
2. **保持工具描述清晰** - 智能体需要了解何时使用每个工具
3. **添加错误处理** - 工具会失败，要优雅处理
4. **设置 max_iterations** - 防止无限循环（默认：15）
5. **启用流式传输** - 长任务的更好用户体验
6. **开发时使用 verbose=True** - 查看智能体推理
7. **测试工具组合** - 确保工具协同工作
8. **使用 LangSmith 监控** - 生产环境必备
9. **缓存工具结果** - 避免冗余 API 调用
10. **版本控制系统提示词** - 跟踪行为变化

## 常见陷阱

1. **工具描述模糊** - 智能体不知道何时使用工具
2. **工具过多** - 智能体会困惑（限制在 5-10 个）
3. **工具没有错误处理** - 一个失败会导致智能体崩溃
4. **循环工具依赖** - 智能体会陷入循环
5. **缺少 max_iterations** - 智能体会永远运行
6. **系统提示词糟糕** - 智能体不遵循指令

## 调试智能体

```python
# 启用详细日志
agent_executor = AgentExecutor(
    agent=agent,
    tools=[calculator],
    verbose=True,  # 查看所有步骤
    return_intermediate_steps=True  # 获取完整追踪
)

result = agent_executor.invoke({"input": "Calculate 25 * 17"})

# 检查中间步骤
for step in result["intermediate_steps"]:
    print(f"Action: {step[0].tool}")
    print(f"Input: {step[0].tool_input}")
    print(f"Output: {step[1]}")
```

## 资源

- **ReAct 论文**：https://arxiv.org/abs/2210.03629
- **LangChain 智能体文档**：https://docs.langchain.com/oss/python/langchain/agents
- **LangSmith 调试**：https://smith.langchain.com
