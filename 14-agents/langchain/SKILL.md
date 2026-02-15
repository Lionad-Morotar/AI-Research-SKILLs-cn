---
name: langchain
description: 用于构建大语言模型驱动应用的框架，支持智能体、链和 RAG。支持多种提供商（OpenAI、Anthropic、Google），500+ 集成，ReAct 智能体、工具调用、内存管理和向量存储检索。适用于构建聊天机器人、问答系统、自主智能体或 RAG 应用。最适合快速原型开发和生产部署。
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [Agents, LangChain, RAG, Tool Calling, ReAct, Memory Management, Vector Stores, LLM Applications, Chatbots, Production]
dependencies: [langchain, langchain-core, langchain-openai, langchain-anthropic]
---

# LangChain - 构建大语言模型应用与智能体及 RAG

最流行的构建大语言模型驱动应用的框架。

## 何时使用 LangChain

**在以下情况使用 LangChain：**
- 构建具有工具调用和推理能力的智能体（ReAct 模式）
- 实现 RAG（检索增强生成）流水线
- 需要轻松切换大语言模型提供商（OpenAI、Anthropic、Google）
- 创建具有对话记忆的聊天机器人
- 大语言模型应用的快速原型开发
- 使用 LangSmith 可观测性的生产部署

**指标**:
- **119,000+ GitHub stars**
- **272,000+ 仓库** 使用 LangChain
- **500+ 集成**（模型、向量存储、工具）
- **3,800+ 贡献者**

**改用替代方案**：
- **LlamaIndex**：专注于 RAG，更适合文档问答
- **LangGraph**：复杂的有状态工作流，更多控制
- **Haystack**：生产级搜索流水线
- **Semantic Kernel**：微软生态系统

## 快速开始

### 安装

```bash
# 核心库（Python 3.10+）
pip install -U langchain

# 使用 OpenAI
pip install langchain-openai

# 使用 Anthropic
pip install langchain-anthropic

# 常用扩展
pip install langchain-community  # 500+ 集成
pip install langchain-chroma     # 向量存储
```

### 基本大语言模型使用

```python
from langchain_anthropic import ChatAnthropic

# 初始化模型
llm = ChatAnthropic(model="claude-sonnet-4-5-20250929")

# 简单补全
response = llm.invoke("Explain quantum computing in 2 sentences")
print(response.content)
```

### 创建智能体（ReAct 模式）

```python
from langchain.agents import create_agent
from langchain_anthropic import ChatAnthropic

# 定义工具
def get_weather(city: str) -> str:
    """Get current weather for a city."""
    return f"It's sunny in {city}, 72°F"

def search_web(query: str) -> str:
    """Search the web for information."""
    return f"Search results for: {query}"

# 创建智能体（<10 行！）
agent = create_agent(
    model=ChatAnthropic(model="claude-sonnet-4-5-20250929"),
    tools=[get_weather, search_web],
    system_prompt="You are a helpful assistant. Use tools when needed."
)

# 运行智能体
result = agent.invoke({"messages": [{"role": "user", "content": "What's the weather in Paris?"}]})
print(result["messages"][-1].content)
```

## 核心概念

### 1. 模型 - 大语言模型抽象

```python
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI

# 轻松切换提供商
llm = ChatOpenAI(model="gpt-4o")
llm = ChatAnthropic(model="claude-sonnet-4-5-20250929")
llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash-exp")

# 流式输出
for chunk in llm.stream("Write a poem"):
    print(chunk.content, end="", flush=True)
```

### 2. 链 - 顺序操作

```python
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate

# 定义提示模板
prompt = PromptTemplate(
    input_variables=["topic"],
    template="Write a 3-sentence summary about {topic}"
)

# 创建链
chain = LLMChain(llm=llm, prompt=prompt)

# 运行链
result = chain.run(topic="machine learning")
```

### 3. 智能体 - 使用工具的推理

**ReAct（推理 + 行动）模式：**

```python
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain.tools import Tool

# 定义自定义工具
calculator = Tool(
    name="Calculator",
    func=lambda x: eval(x),
    description="Useful for math calculations. Input: valid Python expression."
)

# 创建带工具的智能体
agent = create_tool_calling_agent(
    llm=llm,
    tools=[calculator, search_web],
    prompt="Answer questions using available tools"
)

# 创建执行器
agent_executor = AgentExecutor(agent=agent, tools=[calculator], verbose=True)

# 带推理运行
result = agent_executor.invoke({"input": "What is 25 * 17 + 142?"})
```

### 4. 记忆 - 对话历史

```python
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationChain

# 添加记忆以跟踪对话
memory = ConversationBufferMemory()

conversation = ConversationChain(
    llm=llm,
    memory=memory,
    verbose=True
)

# 多轮对话
conversation.predict(input="Hi, I'm Alice")
conversation.predict(input="What's my name?")  # 记住 "Alice"
```

## RAG（检索增强生成）

### 基本 RAG 流水线

```python
from langchain_community.document_loaders import WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain.chains import RetrievalQA

# 1. 加载文档
loader = WebBaseLoader("https://docs.python.org/3/tutorial/")
docs = loader.load()

# 2. 分割成块
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
splits = text_splitter.split_documents(docs)

# 3. 创建嵌入和向量存储
vectorstore = Chroma.from_documents(
    documents=splits,
    embedding=OpenAIEmbeddings()
)

# 4. 创建检索器
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# 5. 创建问答链
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    return_source_documents=True
)

# 6. 查询
result = qa_chain({"query": "What are Python decorators?"})
print(result["result"])
print(f"Sources: {result['source_documents']}")
```

### 带记忆的对话式 RAG

```python
from langchain.chains import ConversationalRetrievalChain

# 带对话记忆的 RAG
qa = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=retriever,
    memory=ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True
    )
)

# 多轮 RAG
qa({"question": "What is Python used for?"})
qa({"question": "Can you elaborate on web development?"})  # 记住上下文
```

## 高级智能体模式

### 结构化输出

```python
from langchain_core.pydantic_v1 import BaseModel, Field

# 定义模式
class WeatherReport(BaseModel):
    city: str = Field(description="City name")
    temperature: float = Field(description="Temperature in Fahrenheit")
    condition: str = Field(description="Weather condition")

# 获取结构化响应
structured_llm = llm.with_structured_output(WeatherReport)
result = structured_llm.invoke("What's the weather in SF? It's 65F and sunny")
print(result.city, result.temperature, result.condition)
```

### 并行工具执行

```python
from langchain.agents import create_tool_calling_agent

# 智能体自动并行化独立的工具调用
agent = create_tool_calling_agent(
    llm=llm,
    tools=[get_weather, search_web, calculator]
)

# 这将并行调用 get_weather("Paris") 和 get_weather("London")
result = agent.invoke({
    "messages": [{"role": "user", "content": "Compare weather in Paris and London"}]
})
```

### 流式智能体执行

```python
# 流式智能体步骤
for step in agent_executor.stream({"input": "Research AI trends"}):
    if "actions" in step:
        print(f"Tool: {step['actions'][0].tool}")
    if "output" in step:
        print(f"Output: {step['output']}")
```

## 常见模式

### 多文档问答

```python
from langchain.chains.qa_with_sources import load_qa_with_sources_chain

# 加载多个文档
docs = [
    loader.load("https://docs.python.org"),
    loader.load("https://docs.numpy.org")
]

# 带来源引用的问答
chain = load_qa_with_sources_chain(llm, chain_type="stuff")
result = chain({"input_documents": docs, "question": "How to use numpy arrays?"})
print(result["output_text"])  # 包含来源引用
```

### 带错误处理的自定义工具

```python
from langchain.tools import tool

@tool
def risky_operation(query: str) -> str:
    """Perform a risky operation that might fail."""
    try:
        # 你的操作在这里
        result = perform_operation(query)
        return f"Success: {result}"
    except Exception as e:
        return f"Error: {str(e)}"

# 智能体优雅地处理错误
agent = create_agent(model=llm, tools=[risky_operation])
```

### LangSmith 可观测性

```python
import os

# 启用追踪
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = "your-api-key"
os.environ["LANGCHAIN_PROJECT"] = "my-project"

# 所有链/智能体自动被追踪
agent = create_agent(model=llm, tools=[calculator])
result = agent.invoke({"input": "Calculate 123 * 456"})

# 在 smith.langchain.com 查看追踪
```

## 向量存储

### Chroma（本地）

```python
from langchain_chroma import Chroma

vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=OpenAIEmbeddings(),
    persist_directory="./chroma_db"
)
```

### Pinecone（云端）

```python
from langchain_pinecone import PineconeVectorStore

vectorstore = PineconeVectorStore.from_documents(
    documents=docs,
    embedding=OpenAIEmbeddings(),
    index_name="my-index"
)
```

### FAISS（相似度搜索）

```python
from langchain_community.vectorstores import FAISS

vectorstore = FAISS.from_documents(docs, OpenAIEmbeddings())
vectorstore.save_local("faiss_index")

# 稍后加载
vectorstore = FAISS.load_local("faiss_index", OpenAIEmbeddings())
```

## 文档加载器

```python
# 网页
from langchain_community.document_loaders import WebBaseLoader
loader = WebBaseLoader("https://example.com")

# PDF
from langchain_community.document_loaders import PyPDFLoader
loader = PyPDFLoader("paper.pdf")

# GitHub
from langchain_community.document_loaders import GithubFileLoader
loader = GithubFileLoader(repo="user/repo", file_filter=lambda x: x.endswith(".py"))

# CSV
from langchain_community.document_loaders import CSVLoader
loader = CSVLoader("data.csv")
```

## 文本分割器

```python
# 递归（推荐用于一般文本）
from langchain.text_splitter import RecursiveCharacterTextSplitter
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", " ", ""]
)

# 代码感知
from langchain.text_splitter import PythonCodeTextSplitter
splitter = PythonCodeTextSplitter(chunk_size=500)

# 语义（按意义）
from langchain_experimental.text_splitter import SemanticChunker
splitter = SemanticChunker(OpenAIEmbeddings())
```

## 最佳实践

1. **从简单开始** - 大多数情况使用 `create_agent()`
2. **启用流式输出** - 长响应有更好的用户体验
3. **添加错误处理** - 工具可能失败，需优雅处理
4. **使用 LangSmith** - 调试智能体必不可少
5. **优化块大小** - RAG 推荐 500-1000 字符
6. **版本控制提示** - 在生产中跟踪变更
7. **缓存嵌入** - 计算成本高，尽可能缓存
8. **监控成本** - 使用 LangSmith 跟踪 token 使用量

## 性能基准

| 操作 | 延迟 | 备注 |
|-----------|---------|-------|
| 简单大语言模型调用 | ~1-2s | 取决于提供商 |
| 带 1 个工具的智能体 | ~3-5s | ReAct 推理开销 |
| RAG 检索 | ~0.5-1s | 向量搜索 + 大语言模型 |
| 嵌入 1000 个文档 | ~10-30s | 取决于模型 |

## LangChain vs LangGraph

| 特性 | LangChain | LangGraph |
|---------|-----------|-----------|
| **最适合** | 快速智能体、RAG | 复杂工作流 |
| **抽象级别** | 高 | 低 |
| **启动代码量** | <10 行 | ~30 行 |
| **控制力** | 简单 | 完全控制 |
| **有状态工作流** | 有限 | 原生支持 |
| **循环图** | 否 | 是 |
| **人工介入** | 基础 | 高级 |

**在以下情况使用 LangGraph：**
- 需要带循环的有状态工作流
- 需要细粒度控制
- 构建多智能体系统
- 具有复杂逻辑的生产应用

## 参考资料

- **[智能体指南](references/agents.md)** - ReAct、工具调用、流式输出
- **[RAG 指南](references/rag.md)** - 文档加载器、检索器、问答链
- **[集成指南](references/integration.md)** - 向量存储、LangSmith、部署

## 资源

- **GitHub**: https://github.com/langchain-ai/langchain ⭐ 119,000+
- **文档**: https://docs.langchain.com
- **API 参考**: https://reference.langchain.com/python
- **LangSmith**: https://smith.langchain.com （可观测性）
- **版本**: 0.3+ （稳定版）
- **许可证**: MIT


