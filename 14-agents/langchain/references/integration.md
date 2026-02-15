# LangChain 集成指南

与向量存储、LangSmith 可观测性和部署的集成。

## 向量存储集成

### Chroma（本地，开源）

```python
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

# 创建向量存储
vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=OpenAIEmbeddings(),
    persist_directory="./chroma_db"
)

# 加载现有存储
vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=OpenAIEmbeddings()
)

# 增量添加文档
vectorstore.add_documents([new_doc1, new_doc2])

# 删除文档
vectorstore.delete(ids=["doc1", "doc2"])
```

### Pinecone（云端，可扩展）

```python
from langchain_pinecone import PineconeVectorStore
import pinecone

# 初始化 Pinecone
pinecone.init(api_key="your-api-key", environment="us-west1-gcp")

# 创建索引（一次性）
pinecone.create_index("my-index", dimension=1536, metric="cosine")

# 创建向量存储
vectorstore = PineconeVectorStore.from_documents(
    documents=docs,
    embedding=OpenAIEmbeddings(),
    index_name="my-index"
)

# 使用元数据过滤器查询
results = vectorstore.similarity_search(
    "Python tutorials",
    k=4,
    filter={"category": "beginner"}
)
```

### FAISS（快速相似度搜索）

```python
from langchain_community.vectorstores import FAISS

# 创建 FAISS 索引
vectorstore = FAISS.from_documents(docs, OpenAIEmbeddings())

# 保存到磁盘
vectorstore.save_local("./faiss_index")

# 从磁盘加载
vectorstore = FAISS.load_local(
    "./faiss_index",
    OpenAIEmbeddings(),
    allow_dangerous_deserialization=True
)

# 合并多个索引
vectorstore1 = FAISS.load_local("./index1", embeddings)
vectorstore2 = FAISS.load_local("./index2", embeddings)
vectorstore1.merge_from(vectorstore2)
```

### Weaviate（生产级，原生机器学习）

```python
from langchain_weaviate import WeaviateVectorStore
import weaviate

# 连接 Weaviate
client = weaviate.Client("http://localhost:8080")

# 创建向量存储
vectorstore = WeaviateVectorStore.from_documents(
    documents=docs,
    embedding=OpenAIEmbeddings(),
    client=client,
    index_name="LangChain"
)

# 混合搜索（向量 + 关键词）
results = vectorstore.similarity_search(
    "Python async",
    k=4,
    alpha=0.5  # 0=关键词, 1=向量, 0.5=混合
)
```

### Qdrant（快速，开源）

```python
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

# 连接 Qdrant
client = QdrantClient(host="localhost", port=6333)

# 创建向量存储
vectorstore = QdrantVectorStore.from_documents(
    documents=docs,
    embedding=OpenAIEmbeddings(),
    collection_name="my_documents",
    client=client
)
```

## LangSmith 可观测性

### 启用追踪

```python
import os

# 设置环境变量
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = "your-langsmith-api-key"
os.environ["LANGCHAIN_PROJECT"] = "my-project"

# 所有链/智能体自动追踪
from langchain.agents import create_agent
from langchain_anthropic import ChatAnthropic

agent = create_agent(
    model=ChatAnthropic(model="claude-sonnet-4-5-20250929"),
    tools=[calculator, search]
)

# 运行 - 自动记录到 LangSmith
result = agent.invoke({"input": "What is 25 * 17?"})

# 在 https://smith.langchain.com 查看追踪
```

### 自定义元数据

```python
from langchain.callbacks import tracing_v2_enabled

# 向追踪添加自定义元数据
with tracing_v2_enabled(
    project_name="my-project",
    tags=["production", "customer-support"],
    metadata={"user_id": "12345", "session_id": "abc"}
):
    result = agent.invoke({"input": "Help me with Python"})
```

### 评估运行

```python
from langsmith import Client

client = Client()

# 创建数据集
dataset = client.create_dataset("qa-eval")
client.create_example(
    dataset_id=dataset.id,
    inputs={"question": "What is Python?"},
    outputs={"answer": "Python is a programming language"}
)

# 评估
from langchain.evaluation import load_evaluator

evaluator = load_evaluator("qa")
results = client.evaluate(
    lambda x: qa_chain(x),
    data=dataset,
    evaluators=[evaluator]
)
```

## 部署模式

### FastAPI 服务器

```python
from fastapi import FastAPI
from pydantic import BaseModel
from langchain.agents import create_agent

app = FastAPI()

# 初始化智能体一次
agent = create_agent(
    model=llm,
    tools=[search, calculator]
)

class Query(BaseModel):
    input: str

@app.post("/chat")
async def chat(query: Query):
    result = agent.invoke({"input": query.input})
    return {"response": result["output"]}

# 运行：uvicorn main:app --reload
```

### 流式响应

```python
from fastapi.responses import StreamingResponse
from langchain.callbacks import AsyncIteratorCallbackHandler

@app.post("/chat/stream")
async def chat_stream(query: Query):
    callback = AsyncIteratorCallbackHandler()

    async def generate():
        async for token in agent.astream({"input": query.input}):
            if "output" in token:
                yield token["output"]

    return StreamingResponse(generate(), media_type="text/plain")
```

### Docker 部署

```dockerfile
# Dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

```bash
# 构建并运行
docker build -t langchain-app .
docker run -p 8000:8000 \
  -e OPENAI_API_KEY=your-key \
  -e LANGCHAIN_API_KEY=your-key \
  langchain-app
```

### Kubernetes 部署

```yaml
# deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: langchain-app
spec:
  replicas: 3
  selector:
    matchLabels:
      app: langchain
  template:
    metadata:
      labels:
        app: langchain
    spec:
      containers:
      - name: langchain
        image: your-registry/langchain-app:latest
        ports:
        - containerPort: 8000
        env:
        - name: OPENAI_API_KEY
          valueFrom:
            secretKeyRef:
              name: langchain-secrets
              key: openai-api-key
        resources:
          requests:
            memory: "512Mi"
            cpu: "500m"
          limits:
            memory: "2Gi"
            cpu: "2000m"
```

## 模型集成

### OpenAI

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="gpt-4o",
    temperature=0,
    max_tokens=1000,
    timeout=30,
    max_retries=2
)
```

### Anthropic

```python
from langchain_anthropic import ChatAnthropic

llm = ChatAnthropic(
    model="claude-sonnet-4-5-20250929",
    temperature=0,
    max_tokens=4096,
    timeout=60
)
```

### Google

```python
from langchain_google_genai import ChatGoogleGenerativeAI

llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash-exp",
    temperature=0
)
```

### 本地模型（Ollama）

```python
from langchain_community.llms import Ollama

llm = Ollama(
    model="llama3",
    base_url="http://localhost:11434"
)
```

### Azure OpenAI

```python
from langchain_openai import AzureChatOpenAI

llm = AzureChatOpenAI(
    azure_endpoint="https://your-endpoint.openai.azure.com/",
    azure_deployment="gpt-4",
    api_version="2024-02-15-preview"
)
```

## 工具集成

### 网页搜索

```python
from langchain_community.tools import DuckDuckGoSearchRun, TavilySearchResults

# DuckDuckGo（免费）
search = DuckDuckGoSearchRun()

# Tavily（最佳质量）
search = TavilySearchResults(api_key="your-key")
```

### 维基百科

```python
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

wikipedia = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())
```

### Python REPL

```python
from langchain_experimental.tools import PythonREPLTool

python_repl = PythonREPLTool()

# 智能体可以执行 Python 代码
agent = create_agent(model=llm, tools=[python_repl])
result = agent.invoke({"input": "Calculate the 10th Fibonacci number"})
```

### Shell 命令

```python
from langchain_community.tools import ShellTool

shell = ShellTool()

# 智能体可以运行 shell 命令
agent = create_agent(model=llm, tools=[shell])
```

### SQL 数据库

```python
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import create_sql_agent

db = SQLDatabase.from_uri("sqlite:///mydatabase.db")

agent = create_sql_agent(
    llm=llm,
    db=db,
    agent_type="openai-tools",
    verbose=True
)

result = agent.run("How many users are in the database?")
```

## 记忆集成

### Redis

```python
from langchain.memory import RedisChatMessageHistory
from langchain.memory import ConversationBufferMemory

# Redis 支持的记忆
message_history = RedisChatMessageHistory(
    url="redis://localhost:6379",
    session_id="user-123"
)

memory = ConversationBufferMemory(
    chat_memory=message_history,
    return_messages=True
)
```

### PostgreSQL

```python
from langchain_postgres import PostgresChatMessageHistory

message_history = PostgresChatMessageHistory(
    connection_string="postgresql://user:pass@localhost/db",
    session_id="user-123"
)
```

### MongoDB

```python
from langchain_mongodb import MongoDBChatMessageHistory

message_history = MongoDBChatMessageHistory(
    connection_string="mongodb://localhost:27017/",
    session_id="user-123"
)
```

## 缓存

### 内存缓存

```python
from langchain.cache import InMemoryCache
from langchain.globals import set_llm_cache

set_llm_cache(InMemoryCache())

# 相同查询使用缓存
response1 = llm.invoke("What is Python?")  # API 调用
response2 = llm.invoke("What is Python?")  # 缓存
```

### SQLite 缓存

```python
from langchain.cache import SQLiteCache

set_llm_cache(SQLiteCache(database_path=".langchain.db"))
```

### Redis 缓存

```python
from langchain.cache import RedisCache
from redis import Redis

set_llm_cache(RedisCache(redis_=Redis(host="localhost", port=6379)))
```

## 监控与日志

### 自定义回调

```python
from langchain.callbacks.base import BaseCallbackHandler

class CustomCallback(BaseCallbackHandler):
    def on_llm_start(self, serialized, prompts, **kwargs):
        print(f"LLM started with prompts: {prompts}")

    def on_llm_end(self, response, **kwargs):
        print(f"LLM finished with: {response}")

    def on_tool_start(self, serialized, input_str, **kwargs):
        print(f"Tool {serialized['name']} started with: {input_str}")

    def on_tool_end(self, output, **kwargs):
        print(f"Tool finished with: {output}")

# 使用回调
agent = create_agent(
    model=llm,
    tools=[calculator],
    callbacks=[CustomCallback()]
)
```

### Token 计数

```python
from langchain.callbacks import get_openai_callback

with get_openai_callback() as cb:
    result = llm.invoke("Write a long story")
    print(f"Tokens used: {cb.total_tokens}")
    print(f"Cost: ${cb.total_cost:.4f}")
```

## 最佳实践

1. **生产环境使用 LangSmith** - 调试必备
2. **积极缓存** - 大语言模型调用很昂贵
3. **设置超时** - 防止请求挂起
4. **添加重试** - 处理瞬态故障
5. **监控成本** - 跟踪 Token 使用
6. **版本控制提示词** - 跟踪变更
7. **使用异步** - I/O 性能更好
8. **持久化记忆** - 不要丢失对话历史
9. **保护 API 密钥** - 使用环境变量
10. **测试集成** - 生产前验证连接

## 资源

- **LangSmith**：https://smith.langchain.com
- **向量存储**：https://python.langchain.com/docs/integrations/vectorstores
- **模型提供商**：https://python.langchain.com/docs/integrations/llms
- **工具**：https://python.langchain.com/docs/integrations/tools
- **部署指南**：https://docs.langchain.com/deploy
