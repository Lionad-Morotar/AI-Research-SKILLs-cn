# Pinecone 部署指南

Pinecone 的生产部署模式。

## 无服务器 vs 基于 Pod

### 无服务器（推荐）

```python
from pinecone import Pinecone, ServerlessSpec

pc = Pinecone(api_key="your-key")

# 创建无服务器索引
pc.create_index(
    name="my-index",
    dimension=1536,
    metric="cosine",
    spec=ServerlessSpec(
        cloud="aws",  # 或 "gcp"、"azure"
        region="us-east-1"
    )
)
```

**优势：**
- 自动扩展
- 按使用付费
- 无需基础设施管理
- 可变负载的成本效益

**使用场景：**
- 可变流量
- 成本优化重要
- 不需要一致的延迟

### 基于 Pod

```python
from pinecone import PodSpec

pc.create_index(
    name="my-index",
    dimension=1536,
    metric="cosine",
    spec=PodSpec(
        environment="us-east1-gcp",
        pod_type="p1.x1",  # 或 p1.x2、p1.x4、p1.x8
        pods=2,  # Pod 数量
        replicas=2  # 高可用
    )
)
```

**优势：**
- 一致的性能
- 可预测的延迟
- 更高的吞吐量
- 专用资源

**使用场景：**
- 生产工作负载
- 需要一致的 p95 延迟
- 需要高吞吐量

## 混合搜索

### 稠密 + 稀疏向量

```python
# 同时使用稠密和稀疏向量插入
index.upsert(vectors=[
    {
        "id": "doc1",
        "values": [0.1, 0.2, ...],  # 稠密（语义）
        "sparse_values": {
            "indices": [10, 45, 123],  # Token ID
            "values": [0.5, 0.3, 0.8]   # TF-IDF/BM25 分数
        },
        "metadata": {"text": "..."}
    }
])

# 混合查询
results = index.query(
    vector=[0.1, 0.2, ...],  # 稠密查询
    sparse_vector={
        "indices": [10, 45],
        "values": [0.5, 0.3]
    },
    top_k=10,
    alpha=0.5  # 0=仅稀疏, 1=仅稠密, 0.5=平衡
)
```

**优势：**
- 两全其美
- 语义 + 关键词匹配
- 比单独使用任一种有更好的召回率

## 多租户命名空间

```python
# 按用户/租户分离数据
index.upsert(
    vectors=[{"id": "doc1", "values": [...]}],
    namespace="user-123"
)

# 查询特定命名空间
results = index.query(
    vector=[...],
    namespace="user-123",
    top_k=5
)

# 列出命名空间
stats = index.describe_index_stats()
print(stats['namespaces'])
```

**使用场景：**
- 多租户 SaaS
- 用户特定的数据隔离
- A/B 测试（生产/暂存命名空间）

## 元数据过滤

### 精确匹配

```python
results = index.query(
    vector=[...],
    filter={"category": "tutorial"},
    top_k=5
)
```

### 范围查询

```python
results = index.query(
    vector=[...],
    filter={"price": {"$gte": 100, "$lte": 500}},
    top_k=5
)
```

### 复杂过滤器

```python
results = index.query(
    vector=[...],
    filter={
        "$and": [
            {"category": {"$in": ["tutorial", "guide"]}},
            {"difficulty": {"$lte": 3}},
            {"published": {"$gte": "2024-01-01"}}
        ]
    },
    top_k=5
)
```

## 最佳实践

1. **开发时使用无服务器** - 成本效益
2. **生产环境切换到 Pod** - 一致的性能
3. **实现命名空间** - 多租户
4. **策略性地添加元数据** - 启用过滤
5. **使用混合搜索** - 更好的质量
6. **批量插入** - 每批 100-200 个向量
7. **监控使用情况** - 检查 Pinecone 仪表板
8. **设置告警** - 使用/成本阈值
9. **定期备份** - 导出重要数据
10. **测试过滤器** - 验证性能

## 资源

- **文档**：https://docs.pinecone.io
- **控制台**：https://app.pinecone.io
