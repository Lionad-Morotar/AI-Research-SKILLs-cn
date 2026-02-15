# 部署指南

将 MLflow 模型部署到生产环境的完整指南。

## 目录
- 部署选项
- 本地服务
- REST API 服务
- Docker 部署
- 云平台部署
- 批量推理
- 生产模式
- 监控

## 部署选项

MLflow 支持多种部署目标：

| 目标 | 用例 | 复杂度 |
|--------|----------|------------|
| **本地服务器** | 开发、测试 | 低 |
| **REST API** | 生产服务 | 中 |
| **Docker** | 容器化部署 | 中 |
| **AWS SageMaker** | 托管 AWS 部署 | 高 |
| **Azure ML** | 托管 Azure 部署 | 高 |
| **Kubernetes** | 可扩展编排 | 高 |
| **批量** | 离线预测 | 低 |

## 本地服务

### 本地服务模型

```bash
# 服务已注册的模型
mlflow models serve -m "models:/product-classifier/Production" -p 5001

# 从运行中服务
mlflow models serve -m "runs:/abc123/model" -p 5001

# 使用自定义主机服务
mlflow models serve -m "models:/my-model/Production" -h 0.0.0.0 -p 8080

# 使用多 worker 服务（用于扩展）
mlflow models serve -m "models:/my-model/Production" -p 5001 --workers 4
```

**输出：**
```
Serving model on http://127.0.0.1:5001
```

### 测试本地服务器

```bash
# 单次预测
curl http://127.0.0.1:5001/invocations \
  -H 'Content-Type: application/json' \
  -d '{
    "inputs": [[1.0, 2.0, 3.0, 4.0]]
  }'

# 批量预测
curl http://127.0.0.1:5001/invocations \
  -H 'Content-Type: application/json' \
  -d '{
    "inputs": [
      [1.0, 2.0, 3.0, 4.0],
      [5.0, 6.0, 7.0, 8.0]
    ]
  }'

# CSV 输入
curl http://127.0.0.1:5001/invocations \
  -H 'Content-Type: text/csv' \
  --data-binary @data.csv
```

### Python 客户端

```python
import requests
import json

url = "http://127.0.0.1:5001/invocations"

data = {
    "inputs": [[1.0, 2.0, 3.0, 4.0]]
}

headers = {"Content-Type": "application/json"}

response = requests.post(url, json=data, headers=headers)
predictions = response.json()

print(predictions)
```

## REST API 服务

### 构建自定义服务 API

```python
from flask import Flask, request, jsonify
import mlflow.pyfunc

app = Flask(__name__)

# 启动时加载模型
model = mlflow.pyfunc.load_model("models:/product-classifier/Production")

@app.route('/predict', methods=['POST'])
def predict():
    """预测端点。"""
    data = request.get_json()
    inputs = data.get('inputs')

    # 进行预测
    predictions = model.predict(inputs)

    return jsonify({
        'predictions': predictions.tolist()
    })

@app.route('/health', methods=['GET'])
def health():
    """健康检查端点。"""
    return jsonify({'status': 'healthy'})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001)
```

### FastAPI 服务

```python
from fastapi import FastAPI
from pydantic import BaseModel
import mlflow.pyfunc
import numpy as np

app = FastAPI()

# 加载模型
model = mlflow.pyfunc.load_model("models:/product-classifier/Production")

class PredictionRequest(BaseModel):
    inputs: list

class PredictionResponse(BaseModel):
    predictions: list

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """进行预测。"""
    inputs = np.array(request.inputs)
    predictions = model.predict(inputs)

    return PredictionResponse(predictions=predictions.tolist())

@app.get("/health")
async def health():
    """健康检查。"""
    return {"status": "healthy"}

# 运行命令: uvicorn main:app --host 0.0.0.0 --port 5001
```

## Docker 部署

### 构建 Docker 镜像

```bash
# 使用 MLflow 构建 Docker 镜像
mlflow models build-docker \
  -m "models:/product-classifier/Production" \
  -n product-classifier:v1

# 使用自定义镜像名构建
mlflow models build-docker \
  -m "runs:/abc123/model" \
  -n my-registry/my-model:latest

# 构建并启用 MLServer（用于 KServe/Seldon）
mlflow models build-docker \
  -m "models:/my-model/Production" \
  -n my-model:v1 \
  --enable-mlserver
```

### 运行 Docker 容器

```bash
# 运行容器
docker run -p 5001:8080 product-classifier:v1

# 使用环境变量运行
docker run \
  -p 5001:8080 \
  -e MLFLOW_TRACKING_URI=http://mlflow-server:5000 \
  product-classifier:v1

# 使用 GPU 支持运行
docker run --gpus all -p 5001:8080 product-classifier:v1
```

### 测试 Docker 容器

```bash
# 测试端点
curl http://localhost:5001/invocations \
  -H 'Content-Type: application/json' \
  -d '{"inputs": [[1.0, 2.0, 3.0, 4.0]]}'
```

### 自定义 Dockerfile

```dockerfile
FROM python:3.9-slim

# 安装 MLflow
RUN pip install mlflow boto3

# 设置工作目录
WORKDIR /app

# 复制模型（从跟踪服务器下载的替代方案）
COPY model/ /app/model/

# 暴露端口
EXPOSE 8080

# 设置环境变量
ENV MLFLOW_TRACKING_URI=http://mlflow-server:5000

# 服务模型
CMD ["mlflow", "models", "serve", "-m", "/app/model", "-h", "0.0.0.0", "-p", "8080"]
```

## 云平台部署

### AWS SageMaker

#### 部署到 SageMaker

```bash
# 构建并推送 Docker 镜像到 ECR
mlflow sagemaker build-and-push-container

# 将模型部署到 SageMaker 端点
mlflow deployments create \
  -t sagemaker \
  -m "models:/product-classifier/Production" \
  --name product-classifier-endpoint \
  --region-name us-west-2 \
  --config instance_type=ml.m5.xlarge \
  --config instance_count=1
```

#### Python API

```python
import mlflow.sagemaker

# 部署到 SageMaker
mlflow.sagemaker.deploy(
    app_name="product-classifier",
    model_uri="models:/product-classifier/Production",
    region_name="us-west-2",
    mode="create",
    instance_type="ml.m5.xlarge",
    instance_count=1,
    vpc_config={
        "SecurityGroupIds": ["sg-123456"],
        "Subnets": ["subnet-123456", "subnet-789012"]
    }
)
```

#### 调用 SageMaker 端点

```python
import boto3
import json

runtime = boto3.client('sagemaker-runtime', region_name='us-west-2')

# 准备输入
data = {
    "inputs": [[1.0, 2.0, 3.0, 4.0]]
}

# 调用端点
response = runtime.invoke_endpoint(
    EndpointName='product-classifier',
    ContentType='application/json',
    Body=json.dumps(data)
)

# 解析响应
predictions = json.loads(response['Body'].read())
print(predictions)
```

#### 更新 SageMaker 端点

```bash
# 使用新模型版本更新端点
mlflow deployments update \
  -t sagemaker \
  -m "models:/product-classifier/Production" \
  --name product-classifier-endpoint
```

#### 删除 SageMaker 端点

```bash
# 删除端点
mlflow deployments delete -t sagemaker --name product-classifier-endpoint
```

### Azure ML

#### 部署到 Azure

```bash
# 部署到 Azure ML
mlflow deployments create \
  -t azureml \
  -m "models:/product-classifier/Production" \
  --name product-classifier-azure \
  --config workspace_name=my-workspace \
  --config resource_group=my-resource-group
```

#### Python API

```python
import mlflow.azureml

# 部署到 Azure ML
mlflow.azureml.deploy(
    model_uri="models:/product-classifier/Production",
    workspace=workspace,
    deployment_config=deployment_config,
    service_name="product-classifier"
)
```

### Kubernetes (KServe)

#### 部署到 Kubernetes

```yaml
# kserve-inference.yaml
apiVersion: serving.kserve.io/v1beta1
kind: InferenceService
metadata:
  name: product-classifier
spec:
  predictor:
    mlflow:
      storageUri: "models:/product-classifier/Production"
      protocolVersion: v2
      runtimeVersion: 1.0.0
```

```bash
# 应用到集群
kubectl apply -f kserve-inference.yaml

# 检查状态
kubectl get inferenceservice product-classifier

# 获取端点 URL
kubectl get inferenceservice product-classifier -o jsonpath='{.status.url}'
```

## 批量推理

### 使用 Spark 进行批量预测

```python
import mlflow.pyfunc
from pyspark.sql import SparkSession

# 将模型加载为 Spark UDF
model_uri = "models:/product-classifier/Production"
predict_udf = mlflow.pyfunc.spark_udf(spark, model_uri)

# 加载数据
df = spark.read.parquet("s3://bucket/data/")

# 应用预测
predictions_df = df.withColumn(
    "prediction",
    predict_udf(*df.columns)
)

# 保存结果
predictions_df.write.parquet("s3://bucket/predictions/")
```

### 使用 Pandas 进行批量预测

```python
import mlflow.pyfunc
import pandas as pd

# 加载模型
model = mlflow.pyfunc.load_model("models:/product-classifier/Production")

# 分批加载数据
batch_size = 10000

for chunk in pd.read_csv("large_data.csv", chunksize=batch_size):
    # 进行预测
    predictions = model.predict(chunk)

    # 保存结果
    chunk['prediction'] = predictions
    chunk.to_csv("predictions.csv", mode='a', header=False, index=False)
```

### 定时批量任务

```python
import mlflow.pyfunc
import pandas as pd
from datetime import datetime

def batch_predict():
    """每日批量预测任务。"""
    # 加载模型
    model = mlflow.pyfunc.load_model("models:/product-classifier/Production")

    # 加载今日数据
    today = datetime.now().strftime("%Y-%m-%d")
    df = pd.read_parquet(f"s3://bucket/data/{today}/")

    # 预测
    predictions = model.predict(df)

    # 保存结果
    df['prediction'] = predictions
    df['prediction_date'] = today
    df.to_parquet(f"s3://bucket/predictions/{today}/")

    print(f"✅ {today} 批量预测完成")

# 使用调度器运行（如 Airflow、cron）
batch_predict()
```

## 生产模式

### 蓝绿部署

```python
import mlflow.pyfunc

# 加载两个模型
blue_model = mlflow.pyfunc.load_model("models:/product-classifier@blue")
green_model = mlflow.pyfunc.load_model("models:/product-classifier@green")

# 切换流量（通过功能标志控制）
def get_model():
    if feature_flag.is_enabled("use_green_model"):
        return green_model
    else:
        return blue_model

# 服务预测
def predict(inputs):
    model = get_model()
    return model.predict(inputs)
```

### 金丝雀部署

```python
import random
import mlflow.pyfunc

# 加载模型
stable_model = mlflow.pyfunc.load_model("models:/product-classifier@stable")
canary_model = mlflow.pyfunc.load_model("models:/product-classifier@canary")

def predict_with_canary(inputs, canary_percentage=10):
    """路由流量：90% 稳定版，10% 金丝雀版。"""
    if random.random() * 100 < canary_percentage:
        model = canary_model
        version = "canary"
    else:
        model = stable_model
        version = "stable"

    predictions = model.predict(inputs)

    # 记录使用的版本
    log_prediction_metrics(version, predictions)

    return predictions
```

### 影子部署

```python
import mlflow.pyfunc
import asyncio

# 加载模型
production_model = mlflow.pyfunc.load_model("models:/product-classifier@production")
shadow_model = mlflow.pyfunc.load_model("models:/product-classifier@shadow")

async def predict_with_shadow(inputs):
    """并行运行影子模型，返回生产结果。"""
    # 生产预测（同步）
    production_preds = production_model.predict(inputs)

    # 影子预测（异步，不阻塞）
    asyncio.create_task(shadow_predict(inputs))

    return production_preds

async def shadow_predict(inputs):
    """运行影子模型并记录结果。"""
    shadow_preds = shadow_model.predict(inputs)

    # 比较预测
    log_shadow_comparison(shadow_preds)
```

### 模型降级

```python
import mlflow.pyfunc

class FallbackModel:
    """出错时降级的模型。"""

    def __init__(self, primary_uri, fallback_uri):
        self.primary = mlflow.pyfunc.load_model(primary_uri)
        self.fallback = mlflow.pyfunc.load_model(fallback_uri)

    def predict(self, inputs):
        try:
            return self.primary.predict(inputs)
        except Exception as e:
            print(f"主模型失败: {e}，使用降级模型")
            return self.fallback.predict(inputs)

# 使用方式
model = FallbackModel(
    primary_uri="models:/product-classifier@latest",
    fallback_uri="models:/product-classifier@stable"
)

predictions = model.predict(inputs)
```

## 监控

### 记录预测

```python
import mlflow

def predict_and_log(model, inputs):
    """进行预测并记录到 MLflow。"""
    with mlflow.start_run(run_name="inference"):
        # 预测
        predictions = model.predict(inputs)

        # 记录输入
        mlflow.log_param("num_inputs", len(inputs))

        # 记录预测
        mlflow.log_metric("avg_prediction", predictions.mean())
        mlflow.log_metric("max_prediction", predictions.max())
        mlflow.log_metric("min_prediction", predictions.min())

        # 记录时间戳
        import time
        mlflow.log_param("timestamp", time.time())

    return predictions
```

### 模型性能监控

```python
import mlflow
from sklearn.metrics import accuracy_score

def monitor_model_performance(model, X_test, y_test):
    """监控生产模型性能。"""
    with mlflow.start_run(run_name="production-monitoring"):
        # 预测
        predictions = model.predict(X_test)

        # 计算指标
        accuracy = accuracy_score(y_test, predictions)

        # 记录指标
        mlflow.log_metric("production_accuracy", accuracy)
        mlflow.log_param("test_samples", len(X_test))

        # 如果性能下降则告警
        if accuracy < 0.85:
            print(f"⚠️  告警：生产准确率降至 {accuracy}")
            # 发送告警（如 Slack、PagerDuty）

# 定期运行（如每日）
monitor_model_performance(model, X_test, y_test)
```

### 请求日志

```python
from flask import Flask, request, jsonify
import mlflow.pyfunc
import time

app = Flask(__name__)
model = mlflow.pyfunc.load_model("models:/product-classifier/Production")

@app.route('/predict', methods=['POST'])
def predict():
    start_time = time.time()

    data = request.get_json()
    inputs = data.get('inputs')

    # 预测
    predictions = model.predict(inputs)

    # 计算延迟
    latency = (time.time() - start_time) * 1000  # ms

    # 记录请求
    with mlflow.start_run(run_name="inference"):
        mlflow.log_metric("latency_ms", latency)
        mlflow.log_param("num_inputs", len(inputs))

    return jsonify({
        'predictions': predictions.tolist(),
        'latency_ms': latency
    })
```

## 最佳实践

### 1. 使用模型注册表 URI

```python
# ✅ 好：从注册表加载
model = mlflow.pyfunc.load_model("models:/product-classifier/Production")

# ❌ 差：硬编码运行 ID
model = mlflow.pyfunc.load_model("runs:/abc123/model")
```

### 2. 实现健康检查

```python
@app.route('/health', methods=['GET'])
def health():
    """全面的健康检查。"""
    try:
        # 检查模型是否加载
        if model is None:
            return jsonify({'status': 'unhealthy', 'reason': 'model not loaded'}), 503

        # 检查模型能否预测
        test_input = [[1.0, 2.0, 3.0, 4.0]]
        _ = model.predict(test_input)

        return jsonify({'status': 'healthy'}), 200

    except Exception as e:
        return jsonify({'status': 'unhealthy', 'reason': str(e)}), 503
```

### 3. 版本化你的部署

```python
# 用模型版本标记 Docker 镜像
mlflow models build-docker \
  -m "models:/product-classifier/Production" \
  -n product-classifier:v5

# 跟踪部署版本
client.set_model_version_tag(
    name="product-classifier",
    version="5",
    key="deployed_as",
    value="product-classifier:v5"
)
```

### 4. 使用环境变量

```python
import os
import mlflow.pyfunc

# 通过环境变量配置
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MODEL_NAME = os.getenv("MODEL_NAME", "product-classifier")
MODEL_STAGE = os.getenv("MODEL_STAGE", "Production")

mlflow.set_tracking_uri(TRACKING_URI)

# 加载模型
model_uri = f"models:/{MODEL_NAME}/{MODEL_STAGE}"
model = mlflow.pyfunc.load_model(model_uri)
```

### 5. 实现优雅关闭

```python
import signal
import sys

def signal_handler(sig, frame):
    """优雅地处理关闭。"""
    print("正在优雅关闭...")

    # 关闭连接
    # 保存状态
    # 完成待处理请求

    sys.exit(0)

signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)
```

## 资源

- **MLflow 部署**: https://mlflow.org/docs/latest/deployment/
- **SageMaker 集成**: https://mlflow.org/docs/latest/python_api/mlflow.sagemaker.html
- **Azure ML 集成**: https://mlflow.org/docs/latest/python_api/mlflow.azureml.html
- **KServe 集成**: https://kserve.github.io/website/latest/modelserving/v1beta1/mlflow/v2/
