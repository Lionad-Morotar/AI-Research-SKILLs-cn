# LlamaIndex 查询引擎指南

查询引擎、模式和自定义的完整指南。

## 什么是查询引擎？

查询引擎为 LlamaIndex 中的检索和响应生成提供动力：
1. 从索引中检索相关块
2. 使用大语言模型 + 上下文生成响应
3. 返回答案（可选带来源）

## 基本查询引擎

```python
from llama_index.core import VectorStoreIndex

index = VectorStoreIndex.from_documents(documents)

# 默认查询引擎
query_engine = index.as_query_engine()
response = query_engine.query("What is the main topic?")
print(response)
```

## 响应模式

### 1. Compact（默认）- 适用于大多数情况

```python
query_engine = index.as_query_engine(
    response_mode="compact"
)

# 组合适合上下文窗口的块
response = query_engine.query("Explain quantum computing")
```

### 2. Tree summarize - 分层摘要

```python
query_engine = index.as_query_engine(
    response_mode="tree_summarize"
)

# 从块构建摘要树
# 最适合：摘要任务、许多检索块
response = query_engine.query("Summarize all the key findings")
```

### 3. Simple summarize - 连接并摘要

```python
query_engine = index.as_query_engine(
    response_mode="simple_summarize"
)

# 连接所有块，然后摘要
# 快速但如果块太多可能丢失上下文
```

### 4. Refine - 迭代优化

```python
query_engine = index.as_query_engine(
    response_mode="refine"
)

# 跨块迭代优化答案
# 最彻底，最慢
# 最适合：需要综合的复杂问题
```

### 5. No text - 仅返回节点

```python
query_engine = index.as_query_engine(
    response_mode="no_text"
)

# 返回检索到的节点，没有大语言模型响应
# 适用于：调试检索、自定义处理
response = query_engine.query("machine learning")
for node in response.source_nodes:
    print(node.text)
```

## 配置选项

### 相似度 top-k

```python
# 返回前 3 个最相似的块
query_engine = index.as_query_engine(
    similarity_top_k=3  # 默认：2
)
```

### 流式传输

```python
# 流式传输响应 token
query_engine = index.as_query_engine(streaming=True)

response = query_engine.query("Explain neural networks")
for text in response.response_gen:
    print(text, end="", flush=True)
```

### 详细模式

```python
# 显示检索和生成过程
query_engine = index.as_query_engine(verbose=True)

response = query_engine.query("What is Python?")
# 打印：检索到的块、提示词、大语言模型调用
```

## 自定义提示词

### 文本 QA 模板

```python
from llama_index.core import PromptTemplate

qa_prompt = PromptTemplate(
    "Context information is below.\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n"
    "Given the context, answer: {query_str}\n"
    "If the context doesn't contain the answer, say 'I don't know'.\n"
    "Answer: "
)

query_engine = index.as_query_engine(text_qa_template=qa_prompt)
```

### Refine 模板

```python
refine_prompt = PromptTemplate(
    "The original query is: {query_str}\n"
    "We have an existing answer: {existing_answer}\n"
    "We have new context: {context_msg}\n"
    "Refine the answer based on new context. "
    "If context isn't useful, return original answer.\n"
    "Refined Answer: "
)

query_engine = index.as_query_engine(
    response_mode="refine",
    refine_template=refine_prompt
)
```

## 节点后处理器

### 元数据过滤

```python
from llama_index.core.postprocessor import MetadataReplacementPostProcessor

postprocessor = MetadataReplacementPostProcessor(
    target_metadata_key="window"  # 用窗口替换节点内容
)

query_engine = index.as_query_engine(
    node_postprocessors=[postprocessor]
)
```

### 相似度阈值

```python
from llama_index.core.postprocessor import SimilarityPostprocessor

# 过滤低于相似度阈值的节点
postprocessor = SimilarityPostprocessor(similarity_cutoff=0.7)

query_engine = index.as_query_engine(
    node_postprocessors=[postprocessor]
)
```

### 重排序

```python
from llama_index.core.postprocessor import SentenceTransformerRerank

# 重排序检索到的节点
reranker = SentenceTransformerRerank(
    model="cross-encoder/ms-marco-MiniLM-L-2-v2",
    top_n=3
)

query_engine = index.as_query_engine(
    node_postprocessors=[reranker],
    similarity_top_k=10  # 检索 10 个，重排序到 3 个
)
```

## 高级查询引擎

### 子问题查询引擎

```python
from llama_index.core.query_engine import SubQuestionQueryEngine
from llama_index.core.tools import QueryEngineTool

# 不同主题的多个索引
python_index = VectorStoreIndex.from_documents(python_docs)
numpy_index = VectorStoreIndex.from_documents(numpy_docs)

# 创建工具
python_tool = QueryEngineTool.from_defaults(
    query_engine=python_index.as_query_engine(),
    description="Useful for Python programming questions"
)
numpy_tool = QueryEngineTool.from_defaults(
    query_engine=numpy_index.as_query_engine(),
    description="Useful for NumPy array questions"
)

# 子问题引擎分解复杂查询
query_engine = SubQuestionQueryEngine.from_defaults(
    query_engine_tools=[python_tool, numpy_tool]
)

# "How do I create numpy arrays in Python?" 变成：
# 1. 查询 numpy_tool 关于数组创建
# 2. 查询 python_tool 关于语法
# 3. 综合答案
response = query_engine.query("How do I create numpy arrays in Python?")
```

### 路由查询引擎

```python
from llama_index.core.query_engine import RouterQueryEngine
from llama_index.core.selectors import LLMSingleSelector

# 根据查询路由到适当的索引
selector = LLMSingleSelector.from_defaults()

query_engine = RouterQueryEngine(
    selector=selector,
    query_engine_tools=[python_tool, numpy_tool]
)

# 自动路由到正确的索引
response = query_engine.query("What is Python?")  # 路由到 python_tool
response = query_engine.query("NumPy broadcasting?")  # 路由到 numpy_tool
```

### 转换查询引擎

```python
from llama_index.core.query_engine import TransformQueryEngine
from llama_index.core.query_transforms import HyDEQueryTransform

# HyDE：检索前生成假设文档
hyde_transform = HyDEQueryTransform(include_original=True)

query_engine = TransformQueryEngine(
    query_engine=base_query_engine,
    query_transform=hyde_transform
)

# 提高检索质量
response = query_engine.query("What are the benefits of Python?")
```

## 聊天引擎（对话式）

### 基本聊天引擎

```python
# 带记忆的聊天引擎
chat_engine = index.as_chat_engine(
    chat_mode="condense_plus_context"
)

# 多轮对话
response1 = chat_engine.chat("What is Python?")
response2 = chat_engine.chat("What are its main features?")  # 记住上下文
response3 = chat_engine.chat("Can you give examples?")
```

### 聊天模式

```python
# 1. condense_plus_context（推荐）
chat_engine = index.as_chat_engine(chat_mode="condense_plus_context")
# 压缩聊天历史 + 检索相关上下文

# 2. context - 简单 RAG
chat_engine = index.as_chat_engine(chat_mode="context")
# 为每个查询检索上下文

# 3. react - 基于智能体
chat_engine = index.as_chat_engine(chat_mode="react")
# 使用带工具的 ReAct 智能体模式

# 4. best - 自动选择最佳模式
chat_engine = index.as_chat_engine(chat_mode="best")
```

### 重置对话

```python
# 清除聊天历史
chat_engine.reset()

# 开始新对话
response = chat_engine.chat("New topic: what is machine learning?")
```

## 结构化输出

### Pydantic 模型

```python
from pydantic import BaseModel
from llama_index.core.output_parsers import PydanticOutputParser

class Summary(BaseModel):
    title: str
    main_points: list[str]
    category: str

output_parser = PydanticOutputParser(output_cls=Summary)

query_engine = index.as_query_engine(
    output_parser=output_parser
)

response = query_engine.query("Summarize the document")
# response 是一个 Pydantic 模型
print(response.title, response.main_points)
```

## 来源跟踪

### 获取来源节点

```python
query_engine = index.as_query_engine()

response = query_engine.query("What is Python?")

# 访问来源节点
for node in response.source_nodes:
    print(f"Text: {node.text}")
    print(f"Score: {node.score}")
    print(f"Metadata: {node.metadata}")
```

## 最佳实践

1. **大多数情况使用 compact 模式** - 良好的平衡
2. **适当设置 similarity_top_k** - 2-5 通常最优
3. **长响应启用流式传输** - 更好的用户体验
4. **添加后处理器提高质量** - 重排序改善结果
5. **对话使用聊天引擎** - 内置记忆
6. **跟踪来源节点** - 向用户引用来源
7. **为领域自定义提示词** - 更好的响应
8. **测试不同的响应模式** - 选择最适合用例的
9. **监控 Token 使用** - 检索 + 生成成本
10. **缓存查询引擎** - 不要每次都重新创建

## 性能技巧

### 缓存

```python
from llama_index.core.storage.chat_store import SimpleChatStore

# 缓存聊天历史
chat_store = SimpleChatStore()
chat_engine = index.as_chat_engine(
    chat_mode="condense_plus_context",
    chat_store=chat_store
)
```

### 异步查询

```python
import asyncio

# 并发请求的异步查询
response = await query_engine.aquery("What is Python?")

# 多个并发查询
responses = await asyncio.gather(
    query_engine.aquery("What is Python?"),
    query_engine.aquery("What is Java?")
)
```

## 资源

- **查询引擎文档**：https://developers.llamaindex.ai/python/framework/modules/querying/
- **响应模式**：https://developers.llamaindex.ai/python/framework/modules/querying/response_modes/
- **聊天引擎**：https://developers.llamaindex.ai/python/framework/modules/chat/
