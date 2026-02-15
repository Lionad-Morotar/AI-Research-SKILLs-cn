# LangChain RAG 指南

使用 LangChain 进行检索增强生成的完整指南。

## 什么是 RAG？

**RAG（检索增强生成）** 结合了：
1. **检索**：从知识库中查找相关文档
2. **生成**：大语言模型使用检索到的上下文生成答案

**优势**：
- 减少幻觉
- 最新信息
- 领域特定知识
- 来源引用

## RAG 流水线组件

### 1. 文档加载

```python
from langchain_community.document_loaders import (
    WebBaseLoader,
    PyPDFLoader,
    TextLoader,
    DirectoryLoader,
    CSVLoader,
    UnstructuredMarkdownLoader
)

# 网页
loader = WebBaseLoader("https://docs.python.org/3/tutorial/")
docs = loader.load()

# PDF 文件
loader = PyPDFLoader("paper.pdf")
docs = loader.load()

# 多个 PDF
loader = DirectoryLoader("./papers/", glob="**/*.pdf", loader_cls=PyPDFLoader)
docs = loader.load()

# 文本文件
loader = TextLoader("data.txt")
docs = loader.load()

# CSV
loader = CSVLoader("data.csv")
docs = loader.load()

# Markdown
loader = UnstructuredMarkdownLoader("README.md")
docs = loader.load()
```

### 2. 文本分割

```python
from langchain.text_splitter import (
    RecursiveCharacterTextSplitter,
    CharacterTextSplitter,
    TokenTextSplitter
)

# 推荐：递归（尝试多种分隔符）
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,        # 每个块的字符数
    chunk_overlap=200,      # 块之间的重叠
    length_function=len,
    separators=["\n\n", "\n", " ", ""]
)

splits = text_splitter.split_documents(docs)

# 基于 Token（精确 Token 限制）
text_splitter = TokenTextSplitter(
    chunk_size=512,         # 每个块的 Token 数
    chunk_overlap=50
)

# 基于字符（简单）
text_splitter = CharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separator="\n\n"
)
```

**块大小建议**：
- **简短回答**：256-512 tokens
- **通用问答**：512-1024 tokens（推荐）
- **长上下文**：1024-2048 tokens
- **重叠**：chunk_size 的 10-20%

### 3. 嵌入

```python
from langchain_openai import OpenAIEmbeddings
from langchain_community.embeddings import (
    HuggingFaceEmbeddings,
    CohereEmbeddings
)

# OpenAI（快速，高质量）
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# HuggingFace（免费，本地）
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2"
)

# Cohere
embeddings = CohereEmbeddings(model="embed-english-v3.0")
```

### 4. 向量存储

```python
from langchain_chroma import Chroma
from langchain_community.vectorstores import FAISS
from langchain_pinecone import PineconeVectorStore

# Chroma（本地，持久化）
vectorstore = Chroma.from_documents(
    documents=splits,
    embedding=embeddings,
    persist_directory="./chroma_db"
)

# FAISS（快速相似度搜索）
vectorstore = FAISS.from_documents(splits, embeddings)
vectorstore.save_local("./faiss_index")

# Pinecone（云端，可扩展）
vectorstore = PineconeVectorStore.from_documents(
    documents=splits,
    embedding=embeddings,
    index_name="my-index"
)
```

### 5. 检索

```python
# 基本检索器（top-k 相似度）
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4}  # 返回前 4 个文档
)

# MMR（最大边际相关性）- 多样化结果
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,
        "fetch_k": 20,      # 获取 20 个，返回多样化的 4 个
        "lambda_mult": 0.5  # 多样性（0=多样化, 1=相似）
    }
)

# 相似度分数阈值
retriever = vectorstore.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={
        "score_threshold": 0.5  # 最小相似度分数
    }
)

# 直接查询文档
docs = retriever.get_relevant_documents("What is Python?")
```

### 6. QA 链

```python
from langchain.chains import RetrievalQA
from langchain_anthropic import ChatAnthropic

llm = ChatAnthropic(model="claude-sonnet-4-5-20250929")

# 基本 QA 链
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    return_source_documents=True
)

# 查询
result = qa_chain({"query": "What are Python decorators?"})
print(result["result"])
print(f"Sources: {len(result['source_documents'])}")
```

## 高级 RAG 模式

### 对话式 RAG

```python
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory

# 添加记忆
memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True,
    output_key="answer"
)

# 对话式 RAG 链
qa = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=retriever,
    memory=memory,
    return_source_documents=True
)

# 多轮对话
result1 = qa({"question": "What is Python used for?"})
result2 = qa({"question": "Can you give examples?"})  # 记住上下文
result3 = qa({"question": "What about web development?"})
```

### 自定义提示词模板

```python
from langchain.prompts import PromptTemplate

# 自定义 QA 提示词
template = """Use the following pieces of context to answer the question.
If you don't know the answer, say so - don't make it up.
Always cite your sources using [Source N] notation.

Context: {context}

Question: {question}

Helpful Answer:"""

prompt = PromptTemplate(
    template=template,
    input_variables=["context", "question"]
)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type_kwargs={"prompt": prompt}
)
```

### 链类型

```python
# 1. Stuff（默认）- 将所有文档放入上下文
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff"  # 快速，如果文档适合上下文则有效
)

# 2. Map-reduce - 总结每个文档，然后合并
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="map_reduce"  # 适用于许多文档
)

# 3. Refine - 迭代优化答案
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="refine"  # 最彻底，最慢
)

# 4. Map-rerank - 对答案评分，返回最佳
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="map_rerank"  # 适用于多种视角
)
```

### 多查询检索

```python
from langchain.retrievers import MultiQueryRetriever

# 生成多个查询以提高召回率
retriever = MultiQueryRetriever.from_llm(
    retriever=vectorstore.as_retriever(),
    llm=llm
)

# "What is Python?" 变成：
# - "What is Python programming language?"
# - "Python language definition"
# - "Overview of Python"
docs = retriever.get_relevant_documents("What is Python?")
```

### 上下文压缩

```python
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor

# 将检索到的文档压缩为仅相关部分
compressor = LLMChainExtractor.from_llm(llm)

compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=vectorstore.as_retriever()
)

# 仅返回相关摘录
compressed_docs = compression_retriever.get_relevant_documents("Python decorators")
```

### 集成检索（混合搜索）

```python
from langchain.retrievers import EnsembleRetriever
from langchain.retrievers import BM25Retriever

# 向量搜索（语义）
vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

# 关键词搜索（BM25）
keyword_retriever = BM25Retriever.from_documents(splits)
keyword_retriever.k = 5

# 结合两者
ensemble_retriever = EnsembleRetriever(
    retrievers=[vector_retriever, keyword_retriever],
    weights=[0.5, 0.5]  # 等权重
)

docs = ensemble_retriever.get_relevant_documents("Python async")
```

## RAG 与智能体

### 基于智能体的 RAG

```python
from langchain.agents import create_tool_calling_agent
from langchain.tools.retriever import create_retriever_tool

# 创建检索器工具
retriever_tool = create_retriever_tool(
    retriever=retriever,
    name="python_docs",
    description="Searches Python documentation for answers about Python programming"
)

# 创建带检索器工具的智能体
agent = create_tool_calling_agent(
    llm=llm,
    tools=[retriever_tool, calculator, search],
    system_prompt="Use python_docs tool for Python questions"
)

# 智能体决定何时检索
from langchain.agents import AgentExecutor
agent_executor = AgentExecutor(agent=agent, tools=[retriever_tool])

result = agent_executor.invoke({"input": "What are Python generators?"})
```

### 多文档智能体

```python
# 多个知识库
python_retriever = create_retriever_tool(
    retriever=python_vectorstore.as_retriever(),
    name="python_docs",
    description="Python programming documentation"
)

numpy_retriever = create_retriever_tool(
    retriever=numpy_vectorstore.as_retriever(),
    name="numpy_docs",
    description="NumPy library documentation"
)

# 智能体选择查询哪个知识库
agent = create_agent(
    model=llm,
    tools=[python_retriever, numpy_retriever, search]
)

result = agent.invoke({"input": "How do I create numpy arrays?"})
```

## 元数据过滤

### 向文档添加元数据

```python
from langchain.schema import Document

# 带元数据的文档
docs = [
    Document(
        page_content="Python is a programming language",
        metadata={"source": "tutorial.pdf", "page": 1, "category": "intro"}
    ),
    Document(
        page_content="Python decorators modify functions",
        metadata={"source": "advanced.pdf", "page": 42, "category": "advanced"}
    )
]

vectorstore = Chroma.from_documents(docs, embeddings)
```

### 按元数据过滤

```python
# 仅从特定来源检索
retriever = vectorstore.as_retriever(
    search_kwargs={
        "k": 4,
        "filter": {"category": "intro"}  # 仅入门文档
    }
)

# 多个过滤器
retriever = vectorstore.as_retriever(
    search_kwargs={
        "k": 4,
        "filter": {
            "category": "advanced",
            "source": "advanced.pdf"
        }
    }
)
```

## 文档预处理

### 清理文档

```python
def preprocess_doc(doc):
    """Clean and normalize document."""
    # 移除多余空白
    doc.page_content = " ".join(doc.page_content.split())

    # 移除特殊字符
    doc.page_content = re.sub(r'[^\w\s]', '', doc.page_content)

    # 小写（可选）
    doc.page_content = doc.page_content.lower()

    return doc

# 应用预处理
clean_docs = [preprocess_doc(doc) for doc in docs]
```

### 提取结构化数据

```python
from langchain.document_transformers import Html2TextTransformer

# HTML 转纯文本
transformer = Html2TextTransformer()
clean_docs = transformer.transform_documents(html_docs)

# 提取表格
from langchain.document_loaders import UnstructuredHTMLLoader

loader = UnstructuredHTMLLoader("data.html")
docs = loader.load()  # 将表格提取为结构化数据
```

## 评估与监控

### 评估检索质量

```python
from langchain.evaluation import load_evaluator

# 相关性评估器
evaluator = load_evaluator("relevance", llm=llm)

# 测试检索
query = "What are Python decorators?"
retrieved_docs = retriever.get_relevant_documents(query)

for doc in retrieved_docs:
    result = evaluator.evaluate_strings(
        input=query,
        prediction=doc.page_content
    )
    print(f"Relevance score: {result['score']}")
```

### 跟踪来源

```python
# 始终返回来源
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    return_source_documents=True
)

result = qa_chain({"query": "What is Python?"})

# 向用户显示来源
print(result["result"])
print("\nSources:")
for i, doc in enumerate(result["source_documents"]):
    print(f"[{i+1}] {doc.metadata.get('source', 'Unknown')}")
    print(f"    {doc.page_content[:100]}...")
```

## 最佳实践

1. **块大小很重要** - 512-1024 tokens 通常最优
2. **添加重叠** - 10-20% 的重叠防止上下文丢失
3. **使用元数据** - 跟踪来源以供引用
4. **测试检索质量** - 生产前评估
5. **混合搜索** - 结合向量 + 关键词获得最佳结果
6. **压缩上下文** - 在大语言模型之前移除不相关部分
7. **缓存嵌入** - 昂贵，尽可能缓存
8. **版本控制索引** - 跟踪知识库变更
9. **监控失败** - 记录检索未找到答案的情况
10. **定期更新** - 保持知识库最新

## 常见陷阱

1. **块太大** - 无法放入上下文
2. **没有重叠** - 重要上下文在边界处丢失
3. **没有元数据** - 无法引用来源
4. **分割不当** - 在句子或段落中间断开
5. **错误的嵌入模型** - 领域不匹配会损害检索
6. **没有重排序** - 结果质量较低
7. **忽略失败** - 检索失败时没有处理

## 性能优化

### 缓存

```python
from langchain.cache import InMemoryCache, SQLiteCache
from langchain.globals import set_llm_cache

# 内存缓存
set_llm_cache(InMemoryCache())

# 持久化缓存
set_llm_cache(SQLiteCache(database_path=".langchain.db"))

# 相同查询使用缓存（更快 + 更便宜）
result1 = qa_chain({"query": "What is Python?"})
result2 = qa_chain({"query": "What is Python?"})  # 缓存
```

### 批处理

```python
# 高效处理多个查询
queries = [
    "What is Python?",
    "What are decorators?",
    "How do I use async?"
]

# 批量检索
all_docs = vectorstore.similarity_search_batch(queries)

# 批量 QA
results = qa_chain.batch([{"query": q} for q in queries])
```

### 异步操作

```python
# 并发查询的异步 RAG
import asyncio

async def async_qa(query):
    return await qa_chain.ainvoke({"query": query})

# 并发运行多个查询
results = await asyncio.gather(
    async_qa("What is Python?"),
    async_qa("What are decorators?")
)
```

## 资源

- **LangChain RAG 文档**：https://docs.langchain.com/oss/python/langchain/rag
- **向量存储**：https://python.langchain.com/docs/integrations/vectorstores
- **文档加载器**：https://python.langchain.com/docs/integrations/document_loaders
- **检索器**：https://python.langchain.com/docs/modules/data_connection/retrievers
