---
name: llamaindex
description: 用于构建大语言模型应用的数据框架，专注于 RAG。擅长文档摄取（300+ 连接器）、索引和查询。支持向量索引、查询引擎、智能体和多模态功能。适用于文档问答、聊天机器人、知识检索或构建 RAG 管道。最适合以数据为中心的大语言模型应用。
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [智能体, LlamaIndex, RAG, 文档摄取, 向量索引, 查询引擎, 知识检索, 数据框架, 多模态, 私有数据, 连接器]
dependencies: [llama-index, openai, anthropic]
---

# LlamaIndex - 大语言模型应用的数据框架

连接大语言模型与你的数据的首选框架。

## 何时使用 LlamaIndex

**在以下情况下使用 LlamaIndex：**
- 构建 RAG（检索增强生成）应用
- 需要对私有数据进行文档问答
- 从多个来源摄取数据（300+ 连接器）
- 为大语言模型创建知识库
- 构建带有企业数据的聊天机器人
- 需要从文档中提取结构化数据

**指标**：
- **45,100+ GitHub 星标**
- **23,000+ 仓库**使用 LlamaIndex
- **300+ 数据连接器**（LlamaHub）
- **1,715+ 贡献者**
- **v0.14.7**（稳定版）

**请使用替代方案：**
- **LangChain**：更通用，更适合智能体
- **Haystack**：生产级搜索管道
- **txtai**：轻量级语义搜索
- **Chroma**：仅需向量存储

## 快速开始

### 安装

```bash
# 入门包（推荐）
pip install llama-index

# 或最小核心 + 特定集成
pip install llama-index-core
pip install llama-index-llms-openai
pip install llama-index-embeddings-openai
```

### 5 行 RAG 示例

```python
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader

# 加载文档
documents = SimpleDirectoryReader("data").load_data()

# 创建索引
index = VectorStoreIndex.from_documents(documents)

# 查询
query_engine = index.as_query_engine()
response = query_engine.query("What did the author do growing up?")
print(response)
```

## 核心概念

### 1. 数据连接器 - 加载文档

```python
from llama_index.core import SimpleDirectoryReader, Document
from llama_index.readers.web import SimpleWebPageReader
from llama_index.readers.github import GithubRepositoryReader

# 文件目录
documents = SimpleDirectoryReader("./data").load_data()

# 网页
reader = SimpleWebPageReader()
documents = reader.load_data(["https://example.com"])

# GitHub 仓库
reader = GithubRepositoryReader(owner="user", repo="repo")
documents = reader.load_data(branch="main")

# 手动创建文档
doc = Document(
    text="This is the document content",
    metadata={"source": "manual", "date": "2025-01-01"}
)
```

### 2. 索引 - 组织数据结构

```python
from llama_index.core import VectorStoreIndex, ListIndex, TreeIndex

# 向量索引（最常用 - 语义搜索）
vector_index = VectorStoreIndex.from_documents(documents)

# 列表索引（顺序扫描）
list_index = ListIndex.from_documents(documents)

# 树索引（层级摘要）
tree_index = TreeIndex.from_documents(documents)

# 保存索引
index.storage_context.persist(persist_dir="./storage")

# 加载索引
from llama_index.core import load_index_from_storage, StorageContext
storage_context = StorageContext.from_defaults(persist_dir="./storage")
index = load_index_from_storage(storage_context)
```

### 3. 查询引擎 - 提问

```python
# 基本查询
query_engine = index.as_query_engine()
response = query_engine.query("What is the main topic?")
print(response)

# 流式响应
query_engine = index.as_query_engine(streaming=True)
response = query_engine.query("Explain quantum computing")
for text in response.response_gen:
    print(text, end="", flush=True)

# 自定义配置
query_engine = index.as_query_engine(
    similarity_top_k=3,          # 返回前 3 个片段
    response_mode="compact",     # 或 "tree_summarize", "simple_summarize"
    verbose=True
)
```

### 4. 检索器 - 查找相关片段

```python
# 向量检索器
retriever = index.as_retriever(similarity_top_k=5)
nodes = retriever.retrieve("machine learning")

# 带过滤
retriever = index.as_retriever(
    similarity_top_k=3,
    filters={"metadata.category": "tutorial"}
)

# 自定义检索器
from llama_index.core.retrievers import BaseRetriever

class CustomRetriever(BaseRetriever):
    def _retrieve(self, query_bundle):
        # 你的自定义检索逻辑
        return nodes
```

## 带工具的智能体

### 基本智能体

```python
from llama_index.core.agent import FunctionAgent
from llama_index.llms.openai import OpenAI

# 定义工具
def multiply(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b

def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b

# 创建智能体
llm = OpenAI(model="gpt-4o")
agent = FunctionAgent.from_tools(
    tools=[multiply, add],
    llm=llm,
    verbose=True
)

# 使用智能体
response = agent.chat("What is 25 * 17 + 142?")
print(response)
```

### RAG 智能体（文档搜索 + 工具）

```python
from llama_index.core.tools import QueryEngineTool

# 像之前一样创建索引
index = VectorStoreIndex.from_documents(documents)

# 将查询引擎封装为工具
query_tool = QueryEngineTool.from_defaults(
    query_engine=index.as_query_engine(),
    name="python_docs",
    description="Useful for answering questions about Python programming"
)

# 带文档搜索和计算器的智能体
agent = FunctionAgent.from_tools(
    tools=[query_tool, multiply, add],
    llm=llm
)

# 智能体决定何时搜索文档 vs 计算
response = agent.chat("According to the docs, what is Python used for?")
```

## 高级 RAG 模式

### 聊天引擎（对话式）

```python
from llama_index.core.chat_engine import CondensePlusContextChatEngine

# 带记忆的聊天
chat_engine = index.as_chat_engine(
    chat_mode="condense_plus_context",  # 或 "context", "react"
    verbose=True
)

# 多轮对话
response1 = chat_engine.chat("What is Python?")
response2 = chat_engine.chat("Can you give examples?")  # 记住上下文
response3 = chat_engine.chat("What about web frameworks?")
```

### 元数据过滤

```python
from llama_index.core.vector_stores import MetadataFilters, ExactMatchFilter

# 按元数据过滤
filters = MetadataFilters(
    filters=[
        ExactMatchFilter(key="category", value="tutorial"),
        ExactMatchFilter(key="difficulty", value="beginner")
    ]
)

retriever = index.as_retriever(
    similarity_top_k=3,
    filters=filters
)

query_engine = index.as_query_engine(filters=filters)
```

### 结构化输出

```python
from pydantic import BaseModel
from llama_index.core.output_parsers import PydanticOutputParser

class Summary(BaseModel):
    title: str
    main_points: list[str]
    conclusion: str

# 获取结构化响应
output_parser = PydanticOutputParser(output_cls=Summary)
query_engine = index.as_query_engine(output_parser=output_parser)

response = query_engine.query("Summarize the document")
summary = response  # Pydantic 模型
print(summary.title, summary.main_points)
```

## 数据摄取模式

### 多种文件类型

```python
# 加载所有支持的格式
documents = SimpleDirectoryReader(
    "./data",
    recursive=True,
    required_exts=[".pdf", ".docx", ".txt", ".md"]
).load_data()
```

### 网页抓取

```python
from llama_index.readers.web import BeautifulSoupWebReader

reader = BeautifulSoupWebReader()
documents = reader.load_data(urls=[
    "https://docs.python.org/3/tutorial/",
    "https://docs.python.org/3/library/"
])
```

### 数据库

```python
from llama_index.readers.database import DatabaseReader

reader = DatabaseReader(
    sql_database_uri="postgresql://user:pass@localhost/db"
)
documents = reader.load_data(query="SELECT * FROM articles")
```

### API 端点

```python
from llama_index.readers.json import JSONReader

reader = JSONReader()
documents = reader.load_data("https://api.example.com/data.json")
```

## 向量存储集成

### Chroma（本地）

```python
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb

# 初始化 Chroma
db = chromadb.PersistentClient(path="./chroma_db")
collection = db.get_or_create_collection("my_collection")

# 创建向量存储
vector_store = ChromaVectorStore(chroma_collection=collection)

# 在索引中使用
from llama_index.core import StorageContext
storage_context = StorageContext.from_defaults(vector_store=vector_store)
index = VectorStoreIndex.from_documents(documents, storage_context=storage_context)
```

### Pinecone（云端）

```python
from llama_index.vector_stores.pinecone import PineconeVectorStore
import pinecone

# 初始化 Pinecone
pinecone.init(api_key="your-key", environment="us-west1-gcp")
pinecone_index = pinecone.Index("my-index")

# 创建向量存储
vector_store = PineconeVectorStore(pinecone_index=pinecone_index)
storage_context = StorageContext.from_defaults(vector_store=vector_store)

index = VectorStoreIndex.from_documents(documents, storage_context=storage_context)
```

### FAISS（快速）

```python
from llama_index.vector_stores.faiss import FaissVectorStore
import faiss

# 创建 FAISS 索引
d = 1536  # 嵌入维度
faiss_index = faiss.IndexFlatL2(d)

vector_store = FaissVectorStore(faiss_index=faiss_index)
storage_context = StorageContext.from_defaults(vector_store=vector_store)

index = VectorStoreIndex.from_documents(documents, storage_context=storage_context)
```

## 自定义配置

### 自定义大语言模型

```python
from llama_index.llms.anthropic import Anthropic
from llama_index.core import Settings

# 设置全局大语言模型
Settings.llm = Anthropic(model="claude-sonnet-4-5-20250929")

# 现在所有查询都使用 Anthropic
query_engine = index.as_query_engine()
```

### 自定义嵌入

```python
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# 使用 HuggingFace 嵌入
Settings.embed_model = HuggingFaceEmbedding(
    model_name="sentence-transformers/all-mpnet-base-v2"
)

index = VectorStoreIndex.from_documents(documents)
```

### 自定义提示模板

```python
from llama_index.core import PromptTemplate

qa_prompt = PromptTemplate(
    "Context: {context_str}\n"
    "Question: {query_str}\n"
    "Answer the question based only on the context. "
    "If the answer is not in the context, say 'I don't know'.\n"
    "Answer: "
)

query_engine = index.as_query_engine(text_qa_template=qa_prompt)
```

## 多模态 RAG

### 图像 + 文本

```python
from llama_index.core import SimpleDirectoryReader
from llama_index.multi_modal_llms.openai import OpenAIMultiModal

# 加载图像和文档
documents = SimpleDirectoryReader(
    "./data",
    required_exts=[".jpg", ".png", ".pdf"]
).load_data()

# 多模态索引
index = VectorStoreIndex.from_documents(documents)

# 使用多模态大语言模型查询
multi_modal_llm = OpenAIMultiModal(model="gpt-4o")
query_engine = index.as_query_engine(llm=multi_modal_llm)

response = query_engine.query("What is in the diagram on page 3?")
```

## 评估

### 响应质量

```python
from llama_index.core.evaluation import RelevancyEvaluator, FaithfulnessEvaluator

# 评估相关性
relevancy = RelevancyEvaluator()
result = relevancy.evaluate_response(
    query="What is Python?",
    response=response
)
print(f"Relevancy: {result.passing}")

# 评估忠实度（无幻觉）
faithfulness = FaithfulnessEvaluator()
result = faithfulness.evaluate_response(
    query="What is Python?",
    response=response
)
print(f"Faithfulness: {result.passing}")
```

## 最佳实践

1. **大多数情况下使用向量索引** - 性能最佳
2. **将索引保存到磁盘** - 避免重复索引
3. **正确分块文档** - 512-1024 tokens 最佳
4. **添加元数据** - 支持过滤和追踪
5. **使用流式输出** - 长响应有更好的用户体验
6. **开发时启用详细模式** - 查看检索过程
7. **评估响应** - 检查相关性和忠实度
8. **对话场景使用聊天引擎** - 内置记忆
9. **持久化存储** - 不要丢失索引
10. **监控成本** - 追踪嵌入和大语言模型使用量

## 常见模式

### 文档问答系统

```python
# 完整的 RAG 管道
documents = SimpleDirectoryReader("docs").load_data()
index = VectorStoreIndex.from_documents(documents)
index.storage_context.persist(persist_dir="./storage")

# 查询
query_engine = index.as_query_engine(
    similarity_top_k=3,
    response_mode="compact",
    verbose=True
)
response = query_engine.query("What is the main topic?")
print(response)
print(f"Sources: {[node.metadata['file_name'] for node in response.source_nodes]}")
```

### 带记忆的聊天机器人

```python
# 对话接口
chat_engine = index.as_chat_engine(
    chat_mode="condense_plus_context",
    verbose=True
)

# 多轮聊天
while True:
    user_input = input("You: ")
    if user_input.lower() == "quit":
        break
    response = chat_engine.chat(user_input)
    print(f"Bot: {response}")
```

## 性能基准

| 操作 | 延迟 | 备注 |
|-----------|---------|-------|
| 索引 100 个文档 | ~10-30s | 一次性，可持久化 |
| 查询（向量） | ~0.5-2s | 检索 + 大语言模型 |
| 流式查询 | ~0.5s 首个 token | 更好的用户体验 |
| 带工具的智能体 | ~3-8s | 多次工具调用 |

## LlamaIndex vs LangChain

| 特性 | LlamaIndex | LangChain |
|---------|------------|-----------|
| **最适合** | RAG、文档问答 | 智能体、通用大语言模型应用 |
| **数据连接器** | 300+（LlamaHub） | 100+ |
| **RAG 重点** | 核心功能 | 众多功能之一 |
| **学习曲线** | RAG 更简单 | 较陡峭 |
| **自定义程度** | 高 | 非常高 |
| **文档质量** | 优秀 | 良好 |

**在以下情况下使用 LlamaIndex：**
- 主要用例是 RAG
- 需要大量数据连接器
- 想要更简单的文档问答 API
- 构建知识检索系统

**在以下情况下使用 LangChain：**
- 构建复杂智能体
- 需要更通用的工具
- 想要更大的灵活性
- 复杂的多步骤工作流

## 参考资料

- **[查询引擎指南](references/query_engines.md)** - 查询模式、自定义、流式输出
- **[智能体指南](references/agents.md)** - 工具创建、RAG 智能体、多步推理
- **[数据连接器指南](references/data_connectors.md)** - 300+ 连接器、自定义加载器

## 资源

- **GitHub**: https://github.com/run-llama/llama_index ⭐ 45,100+
- **文档**: https://developers.llamaindex.ai/python/framework/
- **LlamaHub**: https://llamahub.ai（数据连接器）
- **LlamaCloud**: https://cloud.llamaindex.ai（企业版）
- **Discord**: https://discord.gg/dGcwcsnxhU
- **版本**: 0.14.7+
- **许可证**: MIT


