# 全面跟踪指南

MLflow 实验跟踪的完整指南。

## 目录
- 记录参数
- 记录指标
- 记录产物
- 记录模型
- 自动记录
- 运行和实验
- 搜索和比较

## 记录参数

### 基本参数记录

```python
import mlflow

with mlflow.start_run():
    # 单个参数
    mlflow.log_param("learning_rate", 0.001)
    mlflow.log_param("batch_size", 32)
    mlflow.log_param("optimizer", "Adam")

    # 一次记录多个参数
    mlflow.log_params({
        "epochs": 50,
        "dropout": 0.2,
        "weight_decay": 1e-4,
        "momentum": 0.9
    })
```

### 结构化参数

```python
# 嵌套配置
config = {
    "model": {
        "architecture": "ResNet50",
        "pretrained": True,
        "num_classes": 10
    },
    "training": {
        "lr": 0.001,
        "batch_size": 32,
        "epochs": 50
    },
    "data": {
        "dataset": "ImageNet",
        "augmentation": True
    }
}

with mlflow.start_run():
    # 作为扁平化参数记录
    for section, params in config.items():
        for key, value in params.items():
            mlflow.log_param(f"{section}.{key}", value)

    # 或将整个配置作为产物记录
    mlflow.log_dict(config, "config.json")
```

### 参数最佳实践

```python
with mlflow.start_run():
    # ✅ 好：记录所有超参数
    mlflow.log_params({
        "learning_rate": 0.001,
        "batch_size": 32,
        "optimizer": "Adam",
        "scheduler": "CosineAnnealing",
        "weight_decay": 1e-4
    })

    # ✅ 好：记录数据信息
    mlflow.log_params({
        "dataset": "ImageNet",
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "num_classes": 1000
    })

    # ✅ 好：记录环境信息
    mlflow.log_params({
        "framework": "PyTorch 2.0",
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0)
    })
```

## 记录指标

### 时间序列指标

```python
with mlflow.start_run():
    for epoch in range(num_epochs):
        # 训练
        train_loss, train_acc = train_epoch()

        # 验证
        val_loss, val_acc = validate()

        # 带步骤记录指标
        mlflow.log_metric("train_loss", train_loss, step=epoch)
        mlflow.log_metric("train_accuracy", train_acc, step=epoch)
        mlflow.log_metric("val_loss", val_loss, step=epoch)
        mlflow.log_metric("val_accuracy", val_acc, step=epoch)

        # 记录学习率
        current_lr = optimizer.param_groups[0]['lr']
        mlflow.log_metric("learning_rate", current_lr, step=epoch)
```

### 批次级别指标

```python
with mlflow.start_run():
    global_step = 0

    for epoch in range(num_epochs):
        for batch_idx, (data, target) in enumerate(train_loader):
            loss = train_batch(data, target)

            # 每 100 个批次记录一次
            if global_step % 100 == 0:
                mlflow.log_metric("batch_loss", loss, step=global_step)

            global_step += 1

        # 记录 epoch 指标
        val_loss = validate()
        mlflow.log_metric("epoch_val_loss", val_loss, step=epoch)
```

### 一次记录多个指标

```python
with mlflow.start_run():
    metrics = {
        "train_loss": 0.15,
        "val_loss": 0.18,
        "train_accuracy": 0.95,
        "val_accuracy": 0.92,
        "f1_score": 0.93,
        "precision": 0.94,
        "recall": 0.92
    }

    mlflow.log_metrics(metrics, step=epoch)
```

### 自定义指标

```python
def compute_custom_metrics(y_true, y_pred):
    """计算自定义评估指标。"""
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average='macro'),
        "f1_weighted": f1_score(y_true, y_pred, average='weighted'),
        "precision": precision_score(y_true, y_pred, average='weighted'),
        "recall": recall_score(y_true, y_pred, average='weighted')
    }

with mlflow.start_run():
    predictions = model.predict(X_test)
    metrics = compute_custom_metrics(y_test, predictions)

    # 记录所有指标
    mlflow.log_metrics(metrics)
```

## 记录产物

### 文件和目录

```python
with mlflow.start_run():
    # 记录单个文件
    plt.savefig('loss_curve.png')
    mlflow.log_artifact('loss_curve.png')

    # 记录目录
    os.makedirs('plots', exist_ok=True)
    plt.savefig('plots/train_loss.png')
    plt.savefig('plots/val_loss.png')
    mlflow.log_artifacts('plots')  # 记录整个目录

    # 记录到特定产物路径
    mlflow.log_artifact('model.pkl', artifact_path='models')
    # 存储位置：artifacts/models/model.pkl
```

### JSON 和 YAML

```python
import json
import yaml

with mlflow.start_run():
    # 将字典记录为 JSON
    config = {"lr": 0.001, "batch_size": 32}
    mlflow.log_dict(config, "config.json")

    # 记录为 YAML
    with open('config.yaml', 'w') as f:
        yaml.dump(config, f)
    mlflow.log_artifact('config.yaml')
```

### 文本文件

```python
with mlflow.start_run():
    # 记录训练摘要
    summary = f"""
    训练摘要：
    - 训练轮数：{num_epochs}
    - 最终训练损失：{final_train_loss:.4f}
    - 最终验证损失：{final_val_loss:.4f}
    - 最佳准确率：{best_acc:.4f}
    - 训练时间：{training_time:.2f}s
    """

    with open('summary.txt', 'w') as f:
        f.write(summary)

    mlflow.log_artifact('summary.txt')
```

### 模型检查点

```python
import torch

with mlflow.start_run():
    # 保存检查点
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'accuracy': accuracy
    }

    torch.save(checkpoint, f'checkpoint_epoch_{epoch}.pth')
    mlflow.log_artifact(f'checkpoint_epoch_{epoch}.pth', artifact_path='checkpoints')
```

## 记录模型

### 框架特定记录

```python
# Scikit-learn
import mlflow.sklearn

with mlflow.start_run():
    model = train_sklearn_model()
    mlflow.sklearn.log_model(model, "model")

# PyTorch
import mlflow.pytorch

with mlflow.start_run():
    model = train_pytorch_model()
    mlflow.pytorch.log_model(model, "model")

# TensorFlow/Keras
import mlflow.keras

with mlflow.start_run():
    model = train_keras_model()
    mlflow.keras.log_model(model, "model")

# XGBoost
import mlflow.xgboost

with mlflow.start_run():
    model = train_xgboost_model()
    mlflow.xgboost.log_model(model, "model")
```

### 带签名记录模型

```python
from mlflow.models.signature import infer_signature
import mlflow.sklearn

with mlflow.start_run():
    model = train_model()

    # 从训练数据推断签名
    signature = infer_signature(X_train, model.predict(X_train))

    # 带签名记录
    mlflow.sklearn.log_model(
        model,
        "model",
        signature=signature
    )
```

### 带输入示例记录模型

```python
with mlflow.start_run():
    model = train_model()

    # 带输入示例记录
    input_example = X_train[:5]

    mlflow.sklearn.log_model(
        model,
        "model",
        signature=signature,
        input_example=input_example
    )
```

### 将模型记录到注册表

```python
with mlflow.start_run():
    model = train_model()

    # 一步完成记录和注册
    mlflow.sklearn.log_model(
        model,
        "model",
        registered_model_name="my-classifier"  # 立即注册
    )
```

## 自动记录

### 启用自动记录

```python
import mlflow

# 为所有框架启用
mlflow.autolog()

# 或框架特定
mlflow.sklearn.autolog()
mlflow.pytorch.autolog()
mlflow.keras.autolog()
mlflow.xgboost.autolog()
mlflow.lightgbm.autolog()
```

### Scikit-learn 自动记录

```python
import mlflow
from sklearn.ensemble import RandomForestClassifier

mlflow.sklearn.autolog()

with mlflow.start_run():
    model = RandomForestClassifier(n_estimators=100, max_depth=5)
    model.fit(X_train, y_train)

    # 自动记录：
    # - 参数：n_estimators、max_depth 等
    # - 指标：训练分数、测试分数
    # - 模型：pickle 的模型
    # - 训练时间
```

### PyTorch Lightning 自动记录

```python
import mlflow
import pytorch_lightning as pl

mlflow.pytorch.autolog()

with mlflow.start_run():
    trainer = pl.Trainer(max_epochs=10)
    trainer.fit(model, datamodule=dm)

    # 自动记录：
    # - 模型和训练器的超参数
    # - 训练和验证指标
    # - 模型检查点
```

### 禁用自动记录

```python
# 为特定框架禁用
mlflow.sklearn.autolog(disable=True)

# 禁用所有
mlflow.autolog(disable=True)
```

### 配置自动记录

```python
mlflow.sklearn.autolog(
    log_input_examples=True,  # 记录输入示例
    log_model_signatures=True,  # 记录模型签名
    log_models=True,  # 记录模型
    disable=False,
    exclusive=False,
    disable_for_unsupported_versions=False,
    silent=False
)
```

## 运行和实验

### 创建实验

```python
# 创建实验
experiment_id = mlflow.create_experiment(
    "my-experiment",
    artifact_location="s3://my-bucket/mlflow",
    tags={"project": "classification", "team": "ml-team"}
)

# 设置活动实验
mlflow.set_experiment("my-experiment")

# 获取实验
experiment = mlflow.get_experiment_by_name("my-experiment")
print(f"实验 ID: {experiment.experiment_id}")
```

### 嵌套运行

```python
# 父运行
with mlflow.start_run(run_name="hyperparameter-tuning"):
    parent_run_id = mlflow.active_run().info.run_id

    # 子运行
    for lr in [0.001, 0.01, 0.1]:
        with mlflow.start_run(run_name=f"lr-{lr}", nested=True):
            mlflow.log_param("learning_rate", lr)
            model = train(lr)
            accuracy = evaluate(model)
            mlflow.log_metric("accuracy", accuracy)
```

### 运行标签

```python
with mlflow.start_run():
    # 设置标签
    mlflow.set_tags({
        "model_type": "ResNet50",
        "dataset": "ImageNet",
        "git_commit": get_git_commit(),
        "developer": "alice@company.com"
    })

    # 单个标签
    mlflow.set_tag("production_ready", "true")
```

### 运行备注

```python
with mlflow.start_run():
    # 添加备注
    mlflow.set_tag("mlflow.note.content", """
    ## 实验备注

    - 使用预训练 ResNet50
    - 微调最后 2 层
    - 数据增强：随机翻转、裁剪、旋转
    - 学习率调度：余弦退火

    ## 结果
    - 最佳验证准确率：95.2%
    - 35 个 epoch 后收敛
    """)
```

## 搜索和比较

### 搜索运行

```python
from mlflow.tracking import MlflowClient

client = MlflowClient()

# 获取实验
experiment = mlflow.get_experiment_by_name("my-experiment")
experiment_id = experiment.experiment_id

# 搜索所有运行
runs = client.search_runs(
    experiment_ids=[experiment_id],
    filter_string="",
    order_by=["metrics.accuracy DESC"],
    max_results=10
)

for run in runs:
    print(f"运行 ID: {run.info.run_id}")
    print(f"准确率: {run.data.metrics.get('accuracy', 'N/A')}")
    print(f"参数: {run.data.params}")
    print("---")
```

### 过滤运行

```python
# 按指标过滤
runs = client.search_runs(
    experiment_ids=[experiment_id],
    filter_string="metrics.accuracy > 0.9"
)

# 按参数过滤
runs = client.search_runs(
    experiment_ids=[experiment_id],
    filter_string="params.model = 'ResNet50'"
)

# 复杂过滤
runs = client.search_runs(
    experiment_ids=[experiment_id],
    filter_string="""
        metrics.accuracy > 0.9 AND
        params.learning_rate < 0.01 AND
        tags.dataset = 'ImageNet'
    """
)
```

### 比较最佳运行

```python
def compare_best_runs(experiment_name, metric="accuracy", top_n=5):
    """按指标比较前 N 个运行。"""
    experiment = mlflow.get_experiment_by_name(experiment_name)
    client = MlflowClient()

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"metrics.{metric} > 0",
        order_by=[f"metrics.{metric} DESC"],
        max_results=top_n
    )

    print(f"按 {metric} 排名的前 {top_n} 个运行：")
    print("-" * 80)

    for i, run in enumerate(runs, 1):
        print(f"{i}. 运行 ID: {run.info.run_id}")
        print(f"   {metric}: {run.data.metrics.get(metric, 'N/A')}")
        print(f"   参数: {run.data.params}")
        print()

compare_best_runs("my-experiment", metric="accuracy", top_n=5)
```

### 下载产物

```python
client = MlflowClient()

# 下载产物
run_id = "abc123"
local_path = client.download_artifacts(run_id, "model")
print(f"下载到: {local_path}")

# 下载特定文件
local_file = client.download_artifacts(run_id, "plots/loss_curve.png")
```

## 最佳实践

### 1. 使用描述性名称

```python
# ✅ 好：描述性实验和运行名称
mlflow.set_experiment("sentiment-analysis-bert")

with mlflow.start_run(run_name="bert-base-lr1e-5-bs32-epochs10"):
    train()

# ❌ 差：通用名称
mlflow.set_experiment("experiment1")
with mlflow.start_run():
    train()
```

### 2. 记录全面的元数据

```python
with mlflow.start_run():
    # 超参数
    mlflow.log_params(config)

    # 系统信息
    mlflow.set_tags({
        "git_commit": get_git_commit(),
        "framework": f"PyTorch {torch.__version__}",
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0)
    })

    # 数据信息
    mlflow.log_params({
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "num_classes": num_classes
    })
```

### 3. 跟踪时间

```python
import time

with mlflow.start_run():
    start_time = time.time()

    # 训练
    model = train()

    # 记录训练时间
    training_time = time.time() - start_time
    mlflow.log_metric("training_time_seconds", training_time)
```

### 4. 版本控制集成

```python
import subprocess

def get_git_commit():
    """获取当前 git commit hash。"""
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', 'HEAD']
        ).decode('ascii').strip()
    except:
        return "unknown"

with mlflow.start_run():
    mlflow.set_tag("git_commit", get_git_commit())
    mlflow.set_tag("git_branch", get_git_branch())
```

### 5. 错误处理

```python
with mlflow.start_run():
    try:
        model = train()
        mlflow.set_tag("status", "completed")
    except Exception as e:
        mlflow.set_tag("status", "failed")
        mlflow.set_tag("error", str(e))
        raise
```

## 资源

- **跟踪 API**: https://mlflow.org/docs/latest/tracking.html
- **Python API**: https://mlflow.org/docs/latest/python_api/mlflow.html
- **示例**: https://github.com/mlflow/mlflow/tree/master/examples
