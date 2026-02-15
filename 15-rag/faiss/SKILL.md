---
name: faiss
description: Facebook 的稠密向量高效相似度搜索和聚类库。支持数十亿向量、GPU 加速以及多种索引类型（Flat、IVF、HNSW）。适用于快速 k-NN 搜索、大规模向量检索，或需要纯相似度搜索而无需元数据过滤的场景。最适合高性能应用。
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [RAG, FAISS, 相似度搜索, 向量搜索, Facebook AI, GPU 加速, 十亿级规模, K-NN, HNSW, 高性能, 大规模]
dependencies: [faiss-cpu, faiss-gpu, numpy]
---

# FAISS - 高效相似度搜索

Facebook AI 的十亿级向量相似度搜索库。

## 何时使用 FAISS

**在以下场景使用 FAISS：**
- 需要对大型向量数据集（百万/十亿级）进行快速相似度搜索
- 需要 GPU 加速
- 纯向量相似度（无需元数据过滤）
- 高吞吐量、低延迟至关重要
- 离线/批处理嵌入向量

**数据指标**：
- **31,700+ GitHub 星标**
- Meta/Facebook AI 研究院
- **可处理数十亿向量**
- **C++** 实现，提供 Python 绑定

**替代方案选择**：
- **Chroma/Pinecone**：需要元数据过滤
- **Weaviate**：需要完整数据库功能
- **Annoy**：更简单，功能更少

## 快速开始

### 安装

```bash
# 仅 CPU
pip install faiss-cpu

# GPU 支持
pip install faiss-gpu
```

### 基本用法

```python
import faiss
import numpy as np

# 创建示例数据（1000 个向量，128 维）
d = 128
nb = 1000
vectors = np.random.random((nb, d)).astype('float32')

# 创建索引
index = faiss.IndexFlatL2(d)  # L2 距离
index.add(vectors)             # 添加向量

# 搜索
k = 5  # 查找 5 个最近邻
query = np.random.random((1, d)).astype('float32')
distances, indices = index.search(query, k)

print(f"最近邻: {indices}")
print(f"距离: {distances}")
```

## 索引类型

### 1. Flat（精确搜索）

```python
# L2（欧几里得）距离
index = faiss.IndexFlatL2(d)

# 内积（如果归一化则为余弦相似度）
index = faiss.IndexFlatIP(d)

# 最慢，最准确
```

### 2. IVF（倒排文件）- 快速近似

```python
# 创建量化器
quantizer = faiss.IndexFlatL2(d)

# 创建 100 个聚类的 IVF 索引
nlist = 100
index = faiss.IndexIVFFlat(quantizer, d, nlist)

# 在数据上训练
index.train(vectors)

# 添加向量
index.add(vectors)

# 搜索（nprobe = 要搜索的聚类数）
index.nprobe = 10
distances, indices = index.search(query, k)
```

### 3. HNSW（分层可导航小世界图）- 最佳质量/速度

```python
# HNSW 索引
M = 32  # 每层连接数
index = faiss.IndexHNSWFlat(d, M)

# 无需训练
index.add(vectors)

# 搜索
distances, indices = index.search(query, k)
```

### 4. 乘积量化 - 内存高效

```python
# PQ 可减少 16-32 倍内存
m = 8   # 子量化器数量
nbits = 8
index = faiss.IndexPQ(d, m, nbits)

# 训练并添加
index.train(vectors)
index.add(vectors)
```

## 保存和加载

```python
# 保存索引
faiss.write_index(index, "large.index")

# 加载索引
index = faiss.read_index("large.index")

# 继续使用
distances, indices = index.search(query, k)
```

## GPU 加速

```python
# 单 GPU
res = faiss.StandardGpuResources()
index_cpu = faiss.IndexFlatL2(d)
index_gpu = faiss.index_cpu_to_gpu(res, 0, index_cpu)  # GPU 0

# 多 GPU
index_gpu = faiss.index_cpu_to_all_gpus(index_cpu)

# 比 CPU 快 10-100 倍
```

## LangChain 集成

```python
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

# 创建 FAISS 向量存储
vectorstore = FAISS.from_documents(docs, OpenAIEmbeddings())

# 保存
vectorstore.save_local("faiss_index")

# 加载
vectorstore = FAISS.load_local(
    "faiss_index",
    OpenAIEmbeddings(),
    allow_dangerous_deserialization=True
)

# 搜索
results = vectorstore.similarity_search("query", k=5)
```

## LlamaIndex 集成

```python
from llama_index.vector_stores.faiss import FaissVectorStore
import faiss

# 创建 FAISS 索引
d = 1536
faiss_index = faiss.IndexFlatL2(d)

vector_store = FaissVectorStore(faiss_index=faiss_index)
```

## 最佳实践

1. **选择正确的索引类型** - 小于 1 万用 Flat，1 万到 100 万用 IVF，追求质量用 HNSW
2. **归一化以实现余弦相似度** - 配合归一化向量使用 IndexFlatIP
3. **大数据集使用 GPU** - 快 10-100 倍
4. **保存训练好的索引** - 训练代价高昂
5. **调整 nprobe/ef_search** - 平衡速度/准确性
6. **监控内存** - 大数据集使用 PQ
7. **批量查询** - 更好的 GPU 利用率

## 性能对比

| 索引类型 | 构建时间 | 搜索时间 | 内存 | 准确率 |
|----------|----------|----------|------|--------|
| Flat | 快 | 慢 | 高 | 100% |
| IVF | 中等 | 快 | 中等 | 95-99% |
| HNSW | 慢 | 最快 | 高 | 99% |
| PQ | 中等 | 快 | 低 | 90-95% |

## 资源

- **GitHub**: https://github.com/facebookresearch/faiss ⭐ 31,700+
- **Wiki**: https://github.com/facebookresearch/faiss/wiki
- **许可证**: MIT


