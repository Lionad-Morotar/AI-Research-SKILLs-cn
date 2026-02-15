# 模型注册表指南

MLflow 模型注册表的完整指南，用于版本控制、生命周期管理和协作。

## 目录
- 什么是模型注册表
- 注册模型
- 模型版本
- 阶段转换
- 模型别名（现代方法）
- 搜索模型
- 模型标注
- 协作工作流
- 最佳实践

## 什么是模型注册表

模型注册表是一个集中式模型存储，用于管理 MLflow 模型的完整生命周期。

**关键功能：**
- **版本控制**：自动版本递增（v1, v2, v3...）
- **阶段**：None、Staging、Production、Archived（传统）
- **别名**：champion、challenger、latest（现代方法）
- **标注**：描述、标签、元数据
- **血缘**：跟踪哪些运行产生了模型
- **协作**：团队范围的模型治理
- **部署**：生产模型的单一事实来源

**使用场景：**
- 模型审批工作流
- A/B 测试（champion vs challenger）
- 生产部署跟踪
- 模型性能监控
- 合规性要求

## 注册模型

### 训练时注册

```python
import mlflow
import mlflow.sklearn

with mlflow.start_run():
    model = train_model()

    # 一步完成记录和注册
    mlflow.sklearn.log_model(
        model,
        "model",
        registered_model_name="product-classifier"  # 创建或更新
    )
```

### 训练后注册

```python
from mlflow.tracking import MlflowClient

client = MlflowClient()

# 从实验获取运行 ID
run_id = "abc123"

# 从运行注册模型
model_uri = f"runs:/{run_id}/model"
result = mlflow.register_model(
    model_uri,
    "product-classifier"
)

print(f"模型名称: {result.name}")
print(f"版本: {result.version}")
```

### 带签名注册

```python
from mlflow.models.signature import infer_signature

with mlflow.start_run():
    model = train_model()

    # 推断签名
    signature = infer_signature(X_train, model.predict(X_train))

    # 带签名注册
    mlflow.sklearn.log_model(
        model,
        "model",
        signature=signature,
        registered_model_name="product-classifier"
    )
```

## 模型版本

### 自动版本控制

```python
# 首次注册：创建版本 1
with mlflow.start_run():
    model_v1 = train_model()
    mlflow.sklearn.log_model(model_v1, "model", registered_model_name="my-model")
    # 结果：my-model 版本 1

# 第二次注册：创建版本 2
with mlflow.start_run():
    model_v2 = train_improved_model()
    mlflow.sklearn.log_model(model_v2, "model", registered_model_name="my-model")
    # 结果：my-model 版本 2

# 第三次注册：创建版本 3
with mlflow.start_run():
    model_v3 = train_best_model()
    mlflow.sklearn.log_model(model_v3, "model", registered_model_name="my-model")
    # 结果：my-model 版本 3
```

### 列出模型版本

```python
from mlflow.tracking import MlflowClient

client = MlflowClient()

# 获取所有版本
versions = client.search_model_versions("name='product-classifier'")

for v in versions:
    print(f"版本 {v.version}:")
    print(f"  阶段: {v.current_stage}")
    print(f"  运行 ID: {v.run_id}")
    print(f"  创建时间: {v.creation_timestamp}")
    print(f"  状态: {v.status}")
    print()
```

### 获取特定版本

```python
client = MlflowClient()

# 获取版本详情
version_info = client.get_model_version(
    name="product-classifier",
    version="3"
)

print(f"版本: {version_info.version}")
print(f"阶段: {version_info.current_stage}")
print(f"运行 ID: {version_info.run_id}")
print(f"描述: {version_info.description}")
print(f"标签: {version_info.tags}")
```

### 获取最新版本

```python
# 获取 Production 阶段的最新版本
latest_prod = client.get_latest_versions(
    "product-classifier",
    stages=["Production"]
)

# 获取 Staging 阶段的最新版本
latest_staging = client.get_latest_versions(
    "product-classifier",
    stages=["Staging"]
)

# 获取所有最新版本（每个阶段一个）
all_latest = client.get_latest_versions("product-classifier")
```

## 阶段转换

**注意**：阶段在 MLflow 2.9+ 中已弃用。请改用别名（见下一节）。

### 可用阶段

- **None**：初始状态，尚未测试
- **Staging**：正在测试/验证
- **Production**：已部署到生产环境
- **Archived**：已退役/弃用

### 转换模型

```python
from mlflow.tracking import MlflowClient

client = MlflowClient()

# 提升到 Staging
client.transition_model_version_stage(
    name="product-classifier",
    version=3,
    stage="Staging"
)

# 提升到 Production（归档旧的生产版本）
client.transition_model_version_stage(
    name="product-classifier",
    version=3,
    stage="Production",
    archive_existing_versions=True  # 归档旧的生产模型
)

# 归档旧版本
client.transition_model_version_stage(
    name="product-classifier",
    version=2,
    stage="Archived"
)
```

### 按阶段加载模型

```python
import mlflow.pyfunc

# 加载生产模型
model = mlflow.pyfunc.load_model("models:/product-classifier/Production")

# 加载 staging 模型
staging_model = mlflow.pyfunc.load_model("models:/product-classifier/Staging")

# 加载特定版本
model_v3 = mlflow.pyfunc.load_model("models:/product-classifier/3")

# 使用模型
predictions = model.predict(X_test)
```

## 模型别名（现代方法）

**在 MLflow 2.8 中引入** - 阶段的灵活替代方案。

### 设置别名

```python
from mlflow.tracking import MlflowClient

client = MlflowClient()

# 设置 champion 别名（当前生产模型）
client.set_registered_model_alias(
    name="product-classifier",
    alias="champion",
    version="5"
)

# 设置 challenger 别名（生产候选模型）
client.set_registered_model_alias(
    name="product-classifier",
    alias="challenger",
    version="6"
)

# 设置 latest 别名
client.set_registered_model_alias(
    name="product-classifier",
    alias="latest",
    version="7"
)
```

### 按别名加载模型

```python
import mlflow.pyfunc

# 加载 champion 模型
champion = mlflow.pyfunc.load_model("models:/product-classifier@champion")

# 加载 challenger 模型
challenger = mlflow.pyfunc.load_model("models:/product-classifier@challenger")

# 加载最新模型
latest = mlflow.pyfunc.load_model("models:/product-classifier@latest")

# 用于 A/B 测试
champion_preds = champion.predict(X_test)
challenger_preds = challenger.predict(X_test)
```

### 按别名获取模型

```python
client = MlflowClient()

# 按别名获取版本信息
version_info = client.get_model_version_by_alias(
    name="product-classifier",
    alias="champion"
)

print(f"Champion 版本: {version_info.version}")
print(f"运行 ID: {version_info.run_id}")
```

### 删除别名

```python
# 删除别名
client.delete_registered_model_alias(
    name="product-classifier",
    alias="challenger"
)
```

## 搜索模型

### 搜索所有模型

```python
from mlflow.tracking import MlflowClient

client = MlflowClient()

# 列出所有已注册的模型
models = client.search_registered_models()

for model in models:
    print(f"名称: {model.name}")
    print(f"描述: {model.description}")
    print(f"最新版本: {model.latest_versions}")
    print()
```

### 按名称搜索

```python
# 按名称模式搜索
models = client.search_registered_models(
    filter_string="name LIKE 'product-%'"
)

# 按精确名称搜索
models = client.search_registered_models(
    filter_string="name='product-classifier'"
)
```

### 搜索模型版本

```python
# 查找模型的所有版本
versions = client.search_model_versions("name='product-classifier'")

# 查找生产版本
versions = client.search_model_versions(
    "name='product-classifier' AND current_stage='Production'"
)

# 查找特定运行的版本
versions = client.search_model_versions(
    f"run_id='{run_id}'"
)
```

## 模型标注

### 添加描述

```python
from mlflow.tracking import MlflowClient

client = MlflowClient()

# 更新模型描述
client.update_registered_model(
    name="product-classifier",
    description="ResNet50 分类器用于产品分类。在 100 万张图像上训练，准确率 95%。"
)

# 更新版本描述
client.update_model_version(
    name="product-classifier",
    version="3",
    description="表现最佳的模型。验证准确率：95.2%。在 5 万张图像上测试。"
)
```

### 添加标签

```python
client = MlflowClient()

# 给模型添加标签
client.set_registered_model_tag(
    name="product-classifier",
    key="task",
    value="classification"
)

client.set_registered_model_tag(
    name="product-classifier",
    key="domain",
    value="e-commerce"
)

# 给特定版本添加标签
client.set_model_version_tag(
    name="product-classifier",
    version="3",
    key="validation_status",
    value="approved"
)

client.set_model_version_tag(
    name="product-classifier",
    version="3",
    key="deployed_date",
    value="2025-01-15"
)

client.set_model_version_tag(
    name="product-classifier",
    version="3",
    key="approved_by",
    value="ml-team-lead"
)
```

### 删除标签

```python
# 删除模型标签
client.delete_registered_model_tag(
    name="product-classifier",
    key="old_tag"
)

# 删除版本标签
client.delete_model_version_tag(
    name="product-classifier",
    version="3",
    key="old_version_tag"
)
```

## 协作工作流

### 模型审批工作流

```python
from mlflow.tracking import MlflowClient

client = MlflowClient()

# 1. 数据科学家训练并注册模型
with mlflow.start_run():
    model = train_model()
    mlflow.sklearn.log_model(
        model,
        "model",
        registered_model_name="product-classifier"
    )
    run_id = mlflow.active_run().info.run_id

# 2. 添加审核元数据
version = client.get_latest_versions("product-classifier")[0].version
client.update_model_version(
    name="product-classifier",
    version=version,
    description=f"准确率：95%，F1：0.93，运行：{run_id}"
)

client.set_model_version_tag(
    name="product-classifier",
    version=version,
    key="status",
    value="awaiting_review"
)

# 3. ML 工程师审核和测试
test_accuracy = evaluate_model(model)

if test_accuracy > 0.9:
    # 批准并提升到 staging
    client.set_model_version_tag(
        name="product-classifier",
        version=version,
        key="status",
        value="approved"
    )

    client.transition_model_version_stage(
        name="product-classifier",
        version=version,
        stage="Staging"
    )

# 4. staging 验证后，提升到生产
if staging_tests_pass():
    client.transition_model_version_stage(
        name="product-classifier",
        version=version,
        stage="Production",
        archive_existing_versions=True
    )

    client.set_model_version_tag(
        name="product-classifier",
        version=version,
        key="deployed_by",
        value="ml-ops-team"
    )
```

### A/B 测试工作流

```python
# 设置 champion vs challenger
client = MlflowClient()

# Champion：当前生产模型
client.set_registered_model_alias(
    name="product-classifier",
    alias="champion",
    version="5"
)

# Challenger：新候选模型
client.set_registered_model_alias(
    name="product-classifier",
    alias="challenger",
    version="6"
)

# 在生产代码中
import random

def get_model_for_request():
    """路由 90% 到 champion，10% 到 challenger。"""
    if random.random() < 0.9:
        return mlflow.pyfunc.load_model("models:/product-classifier@champion")
    else:
        return mlflow.pyfunc.load_model("models:/product-classifier@challenger")

# A/B 测试完成后
if challenger_performs_better():
    # 将 challenger 提升为 champion
    client.set_registered_model_alias(
        name="product-classifier",
        alias="champion",
        version="6"
    )

    # 归档旧 champion
    client.delete_registered_model_alias(
        name="product-classifier",
        alias="challenger"
    )
```

### 模型回滚

```python
client = MlflowClient()

# 紧急回滚到之前的生产版本
previous_version = "4"

client.transition_model_version_stage(
    name="product-classifier",
    version=previous_version,
    stage="Production",
    archive_existing_versions=True
)

# 添加回滚元数据
client.set_model_version_tag(
    name="product-classifier",
    version=previous_version,
    key="rollback_reason",
    value="生产环境性能下降"
)

client.set_model_version_tag(
    name="product-classifier",
    version=previous_version,
    key="rollback_date",
    value="2025-01-15"
)
```

## 最佳实践

### 1. 使用描述性名称

```python
# ✅ 好：描述性、领域特定名称
mlflow.sklearn.log_model(model, "model", registered_model_name="ecommerce-product-classifier")
mlflow.sklearn.log_model(model, "model", registered_model_name="fraud-detection-xgboost")

# ❌ 差：通用名称
mlflow.sklearn.log_model(model, "model", registered_model_name="model1")
mlflow.sklearn.log_model(model, "model", registered_model_name="classifier")
```

### 2. 始终添加描述

```python
client = MlflowClient()

# 添加详细版本描述
client.update_model_version(
    name="product-classifier",
    version="5",
    description="""
    ResNet50 产品分类分类器

    性能：
    - 验证准确率：95.2%
    - F1 分数：0.93
    - 推理时间：15ms

    训练：
    - 数据集：ImageNet 子集（120 万张图像）
    - 数据增强：随机翻转、裁剪、旋转
    - 训练轮数：50
    - 批次大小：32

    备注：
    - 在 ImageNet 上预训练
    - 微调最后 2 层
    - 处理 1000 个产品类别
    """
)
```

### 3. 使用标签存储元数据

```python
# 添加全面标签
tags = {
    # 性能
    "accuracy": "0.952",
    "f1_score": "0.93",
    "inference_time_ms": "15",

    # 训练
    "dataset": "imagenet-subset",
    "num_samples": "1200000",
    "epochs": "50",

    # 验证
    "validation_status": "approved",
    "tested_by": "ml-team",
    "test_date": "2025-01-10",

    # 部署
    "deployed_date": "2025-01-15",
    "deployed_by": "mlops-team",
    "environment": "production",

    # 业务
    "use_case": "product-categorization",
    "owner": "data-science-team",
    "stakeholder": "ecommerce-team"
}

for key, value in tags.items():
    client.set_model_version_tag(
        name="product-classifier",
        version="5",
        key=key,
        value=value
    )
```

### 4. 使用别名代替阶段

```python
# ✅ 现代：使用别名（MLflow 2.8+）
client.set_registered_model_alias(name="my-model", alias="champion", version="5")
client.set_registered_model_alias(name="my-model", alias="challenger", version="6")
model = mlflow.pyfunc.load_model("models:/my-model@champion")

# ⚠️ 传统：阶段（MLflow 2.9+ 已弃用）
client.transition_model_version_stage(name="my-model", version=5, stage="Production")
model = mlflow.pyfunc.load_model("models:/my-model/Production")
```

### 5. 跟踪模型血缘

```python
# 将模型版本链接到训练运行
with mlflow.start_run(run_name="product-classifier-training") as run:
    # 记录训练指标
    mlflow.log_params(config)
    mlflow.log_metrics(metrics)

    # 注册模型
    mlflow.sklearn.log_model(
        model,
        "model",
        registered_model_name="product-classifier"
    )

    run_id = run.info.run_id

# 添加血缘元数据
version = client.get_latest_versions("product-classifier")[0].version
client.set_model_version_tag(
    name="product-classifier",
    version=version,
    key="training_run_id",
    value=run_id
)

# 添加数据血缘
client.set_model_version_tag(
    name="product-classifier",
    version=version,
    key="dataset_version",
    value="imagenet-v2-2025-01"
)
```

### 6. 实现审批关卡

```python
def promote_to_production(model_name, version, min_accuracy=0.9):
    """带验证检查将模型提升到生产。"""
    client = MlflowClient()

    # 1. 验证性能
    version_info = client.get_model_version(name=model_name, version=version)

    # 检查是否已批准
    tags = version_info.tags
    if tags.get("validation_status") != "approved":
        raise ValueError("模型未经批准用于生产")

    # 检查准确率阈值
    accuracy = float(tags.get("accuracy", 0))
    if accuracy < min_accuracy:
        raise ValueError(f"准确率 {accuracy} 低于阈值 {min_accuracy}")

    # 2. 提升到生产
    client.transition_model_version_stage(
        name=model_name,
        version=version,
        stage="Production",
        archive_existing_versions=True
    )

    # 3. 添加部署元数据
    from datetime import datetime
    client.set_model_version_tag(
        name=model_name,
        version=version,
        key="deployed_date",
        value=datetime.now().isoformat()
    )

    print(f"✅ 已将 {model_name} v{version} 提升到生产")

# 使用方式
promote_to_production("product-classifier", "5", min_accuracy=0.9)
```

## 资源

- **模型注册表**: https://mlflow.org/docs/latest/model-registry.html
- **模型别名**: https://mlflow.org/docs/latest/model-registry.html#using-model-aliases
- **Python API**: https://mlflow.org/docs/latest/python_api/mlflow.tracking.html#mlflow.tracking.MlflowClient
