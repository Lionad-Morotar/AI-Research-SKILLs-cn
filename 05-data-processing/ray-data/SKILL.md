---
name: ray-data
description: 机器学习工作负载的可扩展数据处理。支持跨 CPU/GPU 的流式执行，支持 Parquet/CSV/JSON/图像格式。与 Ray Train、PyTorch、TensorFlow 集成。可从单机扩展到数百个节点。适用于批量推理、数据预处理、多模态数据加载或分布式 ETL 管道。
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [Data Processing, Ray Data, Distributed Computing, ML Pipelines, Batch Inference, ETL, Scalable, Ray, PyTorch, TensorFlow]
dependencies: ["ray[data]", pyarrow, pandas]
---

# Ray Data - 可扩展的机器学习数据处理

用于机器学习和 AI 工作负载的分布式数据处理库。

## 何时使用 Ray Data

**在以下情况使用 Ray Data：**
- 为机器学习训练处理大型数据集（>100GB）
- 需要在集群中进行分布式数据预处理
- 构建批量推理管道
- 加载多模态数据（图像、音频、视频）
- 将数据处理从笔记本电脑扩展到集群

**核心特性**：
- **流式执行**：处理大于内存的数据
- **GPU 支持**：使用 GPU 加速转换操作
- **框架集成**：PyTorch、TensorFlow、HuggingFace
- **多模态**：图像、Parquet、CSV、JSON、音频、视频

**替代方案**：
- **Pandas**：单机上的小型数据（<1GB）
- **Dask**：表格数据、类 SQL 操作
- **Spark**：企业级 ETL、SQL 查询

## 快速入门

### 安装

```bash
pip install -U 'ray[data]'
```

### 加载和转换数据

```python
import ray

# 读取 Parquet 文件
ds = ray.data.read_parquet("s3://bucket/data/*.parquet")

# 转换数据（惰性执行）
ds = ds.map_batches(lambda batch: {"processed": batch["text"].str.lower()})

# 消费数据
for batch in ds.iter_batches(batch_size=100):
    print(batch)
```

### 与 Ray Train 集成

```python
import ray
from ray.train import ScalingConfig
from ray.train.torch import TorchTrainer

# 创建数据集
train_ds = ray.data.read_parquet("s3://bucket/train/*.parquet")

def train_func(config):
    # 在训练中访问数据集
    train_ds = ray.train.get_dataset_shard("train")

    for epoch in range(10):
        for batch in train_ds.iter_batches(batch_size=32):
            # 在批次上训练
            pass

# 使用 Ray 训练
trainer = TorchTrainer(
    train_func,
    datasets={"train": train_ds},
    scaling_config=ScalingConfig(num_workers=4, use_gpu=True)
)
trainer.fit()
```

## 读取数据

### 从云存储读取

```python
import ray

# Parquet（推荐用于机器学习）
ds = ray.data.read_parquet("s3://bucket/data/*.parquet")

# CSV
ds = ray.data.read_csv("s3://bucket/data/*.csv")

# JSON
ds = ray.data.read_json("gs://bucket/data/*.json")

# 图像
ds = ray.data.read_images("s3://bucket/images/")
```

### 从 Python 对象读取

```python
# 从列表创建
ds = ray.data.from_items([{"id": i, "value": i * 2} for i in range(1000)])

# 从范围创建
ds = ray.data.range(1000000)  # 合成数据

# 从 pandas 创建
import pandas as pd
df = pd.DataFrame({"col1": [1, 2, 3], "col2": [4, 5, 6]})
ds = ray.data.from_pandas(df)
```

## 转换操作

### 批量映射（向量化）

```python
# 批量转换（快速）
def process_batch(batch):
    batch["doubled"] = batch["value"] * 2
    return batch

ds = ds.map_batches(process_batch, batch_size=1000)
```

### 行转换

```python
# 逐行处理（较慢）
def process_row(row):
    row["squared"] = row["value"] ** 2
    return row

ds = ds.map(process_row)
```

### 过滤

```python
# 过滤行
ds = ds.filter(lambda row: row["value"] > 100)
```

### 分组和聚合

```python
# 按列分组
ds = ds.groupby("category").count()

# 自定义聚合
ds = ds.groupby("category").map_groups(lambda group: {"sum": group["value"].sum()})
```

## GPU 加速转换

```python
# 使用 GPU 进行预处理
def preprocess_images_gpu(batch):
    import torch
    images = torch.tensor(batch["image"]).cuda()
    # GPU 预处理
    processed = images * 255
    return {"processed": processed.cpu().numpy()}

ds = ds.map_batches(
    preprocess_images_gpu,
    batch_size=64,
    num_gpus=1  # 请求 GPU
)
```

## 写入数据

```python
# 写入 Parquet
ds.write_parquet("s3://bucket/output/")

# 写入 CSV
ds.write_csv("output/")

# 写入 JSON
ds.write_json("output/")
```

## 性能优化

### 重新分区

```python
# 控制并行度
ds = ds.repartition(100)  # 为 100 核集群创建 100 个块
```

### 批量大小调优

```python
# 更大的批量 = 更快的向量化操作
ds.map_batches(process_fn, batch_size=10000)  # 对比 batch_size=100
```

### 流式执行

```python
# 处理大于内存的数据
ds = ray.data.read_parquet("s3://huge-dataset/")
for batch in ds.iter_batches(batch_size=1000):
    process(batch)  # 流式处理，不加载到内存
```

## 常见模式

### 批量推理

```python
import ray

# 加载模型
def load_model():
    # 每个 worker 加载一次
    return MyModel()

# 推理函数
class BatchInference:
    def __init__(self):
        self.model = load_model()

    def __call__(self, batch):
        predictions = self.model(batch["input"])
        return {"prediction": predictions}

# 运行分布式推理
ds = ray.data.read_parquet("s3://data/")
predictions = ds.map_batches(BatchInference, batch_size=32, num_gpus=1)
predictions.write_parquet("s3://output/")
```

### 数据预处理管道

```python
# 多步骤管道
ds = (
    ray.data.read_parquet("s3://raw/")
    .map_batches(clean_data)
    .map_batches(tokenize)
    .map_batches(augment)
    .write_parquet("s3://processed/")
)
```

## 与机器学习框架集成

### PyTorch

```python
# 转换为 PyTorch
torch_ds = ds.to_torch(label_column="label", batch_size=32)

for batch in torch_ds:
    # batch 是包含张量的字典
    inputs, labels = batch["features"], batch["label"]
```

### TensorFlow

```python
# 转换为 TensorFlow
tf_ds = ds.to_tf(feature_columns=["image"], label_column="label", batch_size=32)

for features, labels in tf_ds:
    # 训练模型
    pass
```

## 支持的数据格式

| 格式 | 读取 | 写入 | 使用场景 |
|--------|------|-------|----------|
| Parquet | ✅ | ✅ | 机器学习数据（推荐） |
| CSV | ✅ | ✅ | 表格数据 |
| JSON | ✅ | ✅ | 半结构化数据 |
| Images | ✅ | ❌ | 计算机视觉 |
| NumPy | ✅ | ✅ | 数组 |
| Pandas | ✅ | ❌ | DataFrames |

## 性能基准

**扩展性**（处理 100GB 数据）：
- 1 节点（16 核）：约 30 分钟
- 4 节点（64 核）：约 8 分钟
- 16 节点（256 核）：约 2 分钟

**GPU 加速**（图像预处理）：
- 仅 CPU：1,000 张图像/秒
- 1 GPU：5,000 张图像/秒
- 4 GPU：18,000 张图像/秒

## 使用案例

**生产部署**：
- **Pinterest**：用于模型训练的最后一公里数据处理
- **ByteDance**：使用多模态大语言模型扩展离线推理
- **Spotify**：用于批量推理的机器学习平台

## 参考资料

- **[转换指南](references/transformations.md)** - Map、filter、groupby 操作
- **[集成指南](references/integration.md)** - Ray Train、PyTorch、TensorFlow

## 资源

- **文档**：https://docs.ray.io/en/latest/data/data.html
- **GitHub**：https://github.com/ray-project/ray ⭐ 36,000+
- **版本**：Ray 2.40.0+
- **示例**：https://docs.ray.io/en/latest/data/examples/overview.html



