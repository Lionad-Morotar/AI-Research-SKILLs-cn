---
name: mlflow
description: 使用 MLflow 追踪机器学习实验、管理带版本控制的模型注册表、将模型部署到生产环境，并复现实验 - 框架无关的机器学习生命周期管理平台
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [MLOps, MLflow, 实验追踪, 模型注册表, 机器学习生命周期, 部署, 模型版本控制, PyTorch, TensorFlow, Scikit-Learn, HuggingFace]
dependencies: [mlflow, sqlalchemy, boto3]
---

# MLflow: 机器学习生命周期管理平台

## 何时使用此 Skill

当你需要以下功能时，请使用 MLflow：
- **追踪机器学习实验**：记录参数、指标和产物
- **管理模型注册表**：支持版本控制和阶段转换
- **部署模型**：部署到各种平台（本地、云端、在线服务）
- **复现实验**：通过项目配置复现实验结果
- **比较模型版本**：对比不同版本的性能指标
- **团队协作**：支持团队工作流协同开发机器学习项目
- **框架集成**：与任何机器学习框架集成（框架无关）

**用户数**：20,000+ 组织 | **GitHub 星标**：23k+ | **许可证**：Apache 2.0

## 安装

```bash
# 安装 MLflow
pip install mlflow

# 安装扩展依赖
pip install mlflow[extras]  # 包含 SQLAlchemy, boto3 等

# 启动 MLflow UI
mlflow ui

# 访问地址 http://localhost:5000
```

## 快速入门

### 基础追踪

```python
import mlflow

# 开始一次运行
with mlflow.start_run():
    # 记录参数
    mlflow.log_param("learning_rate", 0.001)
    mlflow.log_param("batch_size", 32)

    # 你的训练代码
    model = train_model()

    # 记录指标
    mlflow.log_metric("train_loss", 0.15)
    mlflow.log_metric("val_accuracy", 0.92)

    # 记录模型
    mlflow.sklearn.log_model(model, "model")
```

### 自动日志记录

```python
import mlflow
from sklearn.ensemble import RandomForestClassifier

# 启用自动日志记录
mlflow.autolog()

# 训练（自动记录）
model = RandomForestClassifier(n_estimators=100, max_depth=5)
model.fit(X_train, y_train)

# 指标、参数和模型自动记录完成！
```

## 核心概念

### 1. 实验与运行

**实验（Experiment）**：相关运行的逻辑容器
**运行（Run）**：机器学习代码的单次执行（包含参数、指标、产物）

```python
import mlflow

# 创建/设置实验
mlflow.set_experiment("my-experiment")

# 开始一次运行
with mlflow.start_run(run_name="baseline-model"):
    # 记录参数
    mlflow.log_param("model", "ResNet50")
    mlflow.log_param("epochs", 10)

    # 训练
    model = train()

    # 记录指标
    mlflow.log_metric("accuracy", 0.95)

    # 记录模型
    mlflow.pytorch.log_model(model, "model")

# 运行 ID 自动生成
print(f"Run ID: {mlflow.active_run().info.run_id}")
```

### 2. 记录参数

```python
with mlflow.start_run():
    # 单个参数
    mlflow.log_param("learning_rate", 0.001)

    # 多个参数
    mlflow.log_params({
        "batch_size": 32,
        "epochs": 50,
        "optimizer": "Adam",
        "dropout": 0.2
    })

    # 嵌套参数（作为字典）
    config = {
        "model": {
            "architecture": "ResNet50",
            "pretrained": True
        },
        "training": {
            "lr": 0.001,
            "weight_decay": 1e-4
        }
    }

    # 记录为 JSON 字符串或单独参数
    for key, value in config.items():
        mlflow.log_param(key, str(value))
```

### 3. 记录指标

```python
with mlflow.start_run():
    # 训练循环
    for epoch in range(NUM_EPOCHS):
        train_loss = train_epoch()
        val_loss = validate()

        # 每一步记录指标
        mlflow.log_metric("train_loss", train_loss, step=epoch)
        mlflow.log_metric("val_loss", val_loss, step=epoch)

        # 记录多个指标
        mlflow.log_metrics({
            "train_accuracy": train_acc,
            "val_accuracy": val_acc
        }, step=epoch)

    # 记录最终指标（无步数）
    mlflow.log_metric("final_accuracy", final_acc)
```

### 4. 记录产物

```python
with mlflow.start_run():
    # 记录文件
    model.save('model.pkl')
    mlflow.log_artifact('model.pkl')

    # 记录目录
    os.makedirs('plots', exist_ok=True)
    plt.savefig('plots/loss_curve.png')
    mlflow.log_artifacts('plots')

    # 记录文本
    with open('config.txt', 'w') as f:
        f.write(str(config))
    mlflow.log_artifact('config.txt')

    # 记录字典为 JSON
    mlflow.log_dict({'config': config}, 'config.json')
```

### 5. 记录模型

```python
# PyTorch
import mlflow.pytorch

with mlflow.start_run():
    model = train_pytorch_model()
    mlflow.pytorch.log_model(model, "model")

# Scikit-learn
import mlflow.sklearn

with mlflow.start_run():
    model = train_sklearn_model()
    mlflow.sklearn.log_model(model, "model")

# Keras/TensorFlow
import mlflow.keras

with mlflow.start_run():
    model = train_keras_model()
    mlflow.keras.log_model(model, "model")

# HuggingFace Transformers
import mlflow.transformers

with mlflow.start_run():
    mlflow.transformers.log_model(
        transformers_model={
            "model": model,
            "tokenizer": tokenizer
        },
        artifact_path="model"
    )
```

## 自动日志记录

自动为流行框架记录指标、参数和模型。

### 启用自动日志记录

```python
import mlflow

# 为所有支持的框架启用
mlflow.autolog()

# 或为特定框架启用
mlflow.sklearn.autolog()
mlflow.pytorch.autolog()
mlflow.keras.autolog()
mlflow.xgboost.autolog()
```

### Scikit-learn 自动日志记录

```python
import mlflow
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# 启用自动日志记录
mlflow.sklearn.autolog()

# 分割数据
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# 训练（自动记录参数、指标、模型）
with mlflow.start_run():
    model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    model.fit(X_train, y_train)

    # 指标如 accuracy、f1_score 自动记录
    # 模型自动记录
    # 训练时长自动记录
```

### PyTorch Lightning 自动日志记录

```python
import mlflow
import pytorch_lightning as pl

# 启用自动日志记录
mlflow.pytorch.autolog()

# 训练
with mlflow.start_run():
    trainer = pl.Trainer(max_epochs=10)
    trainer.fit(model, datamodule=dm)

    # 超参数自动记录
    # 训练指标自动记录
    # 最佳模型检查点自动记录
```

## 模型注册表

通过版本控制和阶段转换管理模型生命周期。

### 注册模型

```python
import mlflow

# 记录并注册模型
with mlflow.start_run():
    model = train_model()

    # 记录模型
    mlflow.sklearn.log_model(
        model,
        "model",
        registered_model_name="my-classifier"  # 立即注册
    )

# 或稍后注册
run_id = "abc123"
model_uri = f"runs:/{run_id}/model"
mlflow.register_model(model_uri, "my-classifier")
```

### 模型阶段

模型阶段转换：**None** → **Staging** → **Production** → **Archived**

```python
from mlflow.tracking import MlflowClient

client = MlflowClient()

# 提升至预发布阶段
client.transition_model_version_stage(
    name="my-classifier",
    version=3,
    stage="Staging"
)

# 提升至生产阶段
client.transition_model_version_stage(
    name="my-classifier",
    version=3,
    stage="Production",
    archive_existing_versions=True  # 归档旧的生产版本
)

# 归档模型
client.transition_model_version_stage(
    name="my-classifier",
    version=2,
    stage="Archived"
)
```

### 从注册表加载模型

```python
import mlflow.pyfunc

# 加载最新的生产模型
model = mlflow.pyfunc.load_model("models:/my-classifier/Production")

# 加载特定版本
model = mlflow.pyfunc.load_model("models:/my-classifier/3")

# 从预发布阶段加载
model = mlflow.pyfunc.load_model("models:/my-classifier/Staging")

# 使用模型
predictions = model.predict(X_test)
```

### 模型版本控制

```python
client = MlflowClient()

# 列出所有版本
versions = client.search_model_versions("name='my-classifier'")

for v in versions:
    print(f"Version {v.version}: {v.current_stage}")

# 按阶段获取最新版本
latest_prod = client.get_latest_versions("my-classifier", stages=["Production"])
latest_staging = client.get_latest_versions("my-classifier", stages=["Staging"])

# 获取模型版本详情
version_info = client.get_model_version(name="my-classifier", version="3")
print(f"Run ID: {version_info.run_id}")
print(f"Stage: {version_info.current_stage}")
print(f"Tags: {version_info.tags}")
```

### 模型标注

```python
client = MlflowClient()

# 添加描述
client.update_model_version(
    name="my-classifier",
    version="3",
    description="ResNet50 classifier trained on 1M images with 95% accuracy"
)

# 添加标签
client.set_model_version_tag(
    name="my-classifier",
    version="3",
    key="validation_status",
    value="approved"
)

client.set_model_version_tag(
    name="my-classifier",
    version="3",
    key="deployed_date",
    value="2025-01-15"
)
```

## 搜索运行

通过编程方式查找运行记录。

```python
from mlflow.tracking import MlflowClient

client = MlflowClient()

# 搜索实验中的所有运行
experiment_id = client.get_experiment_by_name("my-experiment").experiment_id
runs = client.search_runs(
    experiment_ids=[experiment_id],
    filter_string="metrics.accuracy > 0.9",
    order_by=["metrics.accuracy DESC"],
    max_results=10
)

for run in runs:
    print(f"Run ID: {run.info.run_id}")
    print(f"Accuracy: {run.data.metrics['accuracy']}")
    print(f"Params: {run.data.params}")

# 使用复杂过滤条件搜索
runs = client.search_runs(
    experiment_ids=[experiment_id],
    filter_string="""
        metrics.accuracy > 0.9 AND
        params.model = 'ResNet50' AND
        tags.dataset = 'ImageNet'
    """,
    order_by=["metrics.f1_score DESC"]
)
```

## 集成示例

### PyTorch

```python
import mlflow
import torch
import torch.nn as nn

# 启用自动日志记录
mlflow.pytorch.autolog()

with mlflow.start_run():
    # 记录配置
    config = {
        "lr": 0.001,
        "epochs": 10,
        "batch_size": 32
    }
    mlflow.log_params(config)

    # 训练
    model = create_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])

    for epoch in range(config["epochs"]):
        train_loss = train_epoch(model, optimizer, train_loader)
        val_loss, val_acc = validate(model, val_loader)

        # 记录指标
        mlflow.log_metrics({
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": val_acc
        }, step=epoch)

    # 记录模型
    mlflow.pytorch.log_model(model, "model")
```

### HuggingFace Transformers

```python
import mlflow
from transformers import Trainer, TrainingArguments

# 启用自动日志记录
mlflow.transformers.autolog()

training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=3,
    per_device_train_batch_size=16,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True
)

# 开始 MLflow 运行
with mlflow.start_run():
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset
    )

    # 训练（自动记录）
    trainer.train()

    # 记录最终模型到注册表
    mlflow.transformers.log_model(
        transformers_model={
            "model": trainer.model,
            "tokenizer": tokenizer
        },
        artifact_path="model",
        registered_model_name="hf-classifier"
    )
```

### XGBoost

```python
import mlflow
import xgboost as xgb

# 启用自动日志记录
mlflow.xgboost.autolog()

with mlflow.start_run():
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)

    params = {
        'max_depth': 6,
        'learning_rate': 0.1,
        'objective': 'binary:logistic',
        'eval_metric': ['logloss', 'auc']
    }

    # 训练（自动记录）
    model = xgb.train(
        params,
        dtrain,
        num_boost_round=100,
        evals=[(dtrain, 'train'), (dval, 'val')],
        early_stopping_rounds=10
    )

    # 模型和指标自动记录
```

## 最佳实践

### 1. 使用实验组织

```python
# ✅ 推荐：为不同任务创建独立实验
mlflow.set_experiment("sentiment-analysis")
mlflow.set_experiment("image-classification")
mlflow.set_experiment("recommendation-system")

# ❌ 不推荐：所有内容放在一个实验中
mlflow.set_experiment("all-models")
```

### 2. 使用描述性运行名称

```python
# ✅ 推荐：描述性名称
with mlflow.start_run(run_name="resnet50-imagenet-lr0.001-bs32"):
    train()

# ❌ 不推荐：无名称（自动生成 UUID）
with mlflow.start_run():
    train()
```

### 3. 记录全面的元数据

```python
with mlflow.start_run():
    # 记录超参数
    mlflow.log_params({
        "learning_rate": 0.001,
        "batch_size": 32,
        "epochs": 50
    })

    # 记录系统信息
    mlflow.set_tags({
        "dataset": "ImageNet",
        "framework": "PyTorch 2.0",
        "gpu": "A100",
        "git_commit": get_git_commit()
    })

    # 记录数据信息
    mlflow.log_param("train_samples", len(train_dataset))
    mlflow.log_param("val_samples", len(val_dataset))
```

### 4. 追踪模型血缘

```python
# 关联运行以理解血缘关系
with mlflow.start_run(run_name="preprocessing"):
    data = preprocess()
    mlflow.log_artifact("data.csv")
    preprocessing_run_id = mlflow.active_run().info.run_id

with mlflow.start_run(run_name="training"):
    # 引用父运行
    mlflow.set_tag("preprocessing_run_id", preprocessing_run_id)
    model = train(data)
```

### 5. 使用模型注册表进行部署

```python
# ✅ 推荐：使用注册表获取生产模型
model_uri = "models:/my-classifier/Production"
model = mlflow.pyfunc.load_model(model_uri)

# ❌ 不推荐：硬编码运行 ID
model_uri = "runs:/abc123/model"
model = mlflow.pyfunc.load_model(model_uri)
```

## 部署

### 本地模型服务

```bash
# 服务注册模型
mlflow models serve -m "models:/my-classifier/Production" -p 5001

# 从运行服务模型
mlflow models serve -m "runs:/<RUN_ID>/model" -p 5001

# 测试端点
curl http://127.0.0.1:5001/invocations -H 'Content-Type: application/json' -d '{
  "inputs": [[1.0, 2.0, 3.0, 4.0]]
}'
```

### 部署到云端

```bash
# 部署到 AWS SageMaker
mlflow sagemaker deploy -m "models:/my-classifier/Production" --region-name us-west-2

# 部署到 Azure ML
mlflow azureml deploy -m "models:/my-classifier/Production"
```

## 配置

### 追踪服务器

```bash
# 启动带后端存储的追踪服务器
mlflow server \
  --backend-store-uri postgresql://user:password@localhost/mlflow \
  --default-artifact-root s3://my-bucket/mlflow \
  --host 0.0.0.0 \
  --port 5000
```

### 客户端配置

```python
import mlflow

# 设置追踪 URI
mlflow.set_tracking_uri("http://localhost:5000")

# 或使用环境变量
# export MLFLOW_TRACKING_URI=http://localhost:5000
```

## 资源

- **文档**：https://mlflow.org/docs/latest
- **GitHub**：https://github.com/mlflow/mlflow (23k+ 星标)
- **示例**：https://github.com/mlflow/mlflow/tree/master/examples
- **社区**：https://mlflow.org/community

## 另见

- `references/tracking.md` - 全面追踪指南
- `references/model-registry.md` - 模型生命周期管理
- `references/deployment.md` - 生产部署模式


