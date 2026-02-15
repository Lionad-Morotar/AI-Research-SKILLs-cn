---
name: skypilot-multi-cloud-orchestration
description: 多云编排工具，用于机器学习工作负载并自动优化成本。适用于需要跨多个云平台运行训练或批处理任务、利用抢占式实例自动恢复、或跨供应商优化 GPU 成本的场景。
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [Infrastructure, Multi-Cloud, Orchestration, GPU, Cost Optimization, SkyPilot]
dependencies: [skypilot>=0.7.0]
---

# SkyPilot 多云编排

使用 SkyPilot 跨云运行机器学习工作负载并自动优化成本的完整指南。

## 何时使用 SkyPilot

**以下场景使用 SkyPilot：**
- 跨多个云平台（AWS、GCP、Azure 等）运行机器学习工作负载
- 需要自动选择云/区域以优化成本
- 在抢占式实例上运行长时间任务并自动恢复
- 管理分布式多节点训练
- 需要 20+ 云供应商的统一接口
- 需要避免供应商锁定

**核心特性：**
- **多云支持**：AWS、GCP、Azure、Kubernetes、Lambda、RunPod 等 20+ 供应商
- **成本优化**：自动选择最便宜的云/区域
- **抢占式实例**：3-6 倍成本节省，支持自动恢复
- **分布式训练**：支持 gang scheduling 的多节点任务
- **托管任务**：自动恢复、检查点、容错
- **Sky Serve**：支持自动扩缩容的模型服务

**替代方案：**
- **Modal**：更简单的无服务器 GPU，Python 原生 API
- **RunPod**：单云持久化 Pod
- **Kubernetes**：已有的 K8s 基础设施
- **Ray**：纯 Ray 生态编排

## 快速开始

### 安装

```bash
pip install "skypilot[aws,gcp,azure,kubernetes]"

# 验证云凭证
sky check
```

### Hello World

创建 `hello.yaml`：
```yaml
resources:
  accelerators: T4:1

run: |
  nvidia-smi
  echo "Hello from SkyPilot!"
```

启动：
```bash
sky launch -c hello hello.yaml

# SSH 连接集群
ssh hello

# 终止集群
sky down hello
```

## 核心概念

### Task YAML 结构

```yaml
# 任务名称（可选）
name: my-task

# 资源需求
resources:
  cloud: aws              # 可选：省略则自动选择
  region: us-west-2       # 可选：省略则自动选择
  accelerators: A100:4    # GPU 类型和数量
  cpus: 8+                # 最小 CPU 数
  memory: 32+             # 最小内存（GB）
  use_spot: true          # 使用抢占式实例
  disk_size: 256          # 磁盘大小（GB）

# 分布式训练节点数
num_nodes: 2

# 工作目录（同步到 ~/sky_workdir）
workdir: .

# 安装命令（仅运行一次）
setup: |
  pip install -r requirements.txt

# 运行命令
run: |
  python train.py
```

### 常用命令

| 命令 | 用途 |
|---------|---------|
| `sky launch` | 启动集群并运行任务 |
| `sky exec` | 在已有集群上运行任务 |
| `sky status` | 显示集群状态 |
| `sky stop` | 停止集群（保留状态） |
| `sky down` | 终止集群 |
| `sky logs` | 查看任务日志 |
| `sky queue` | 显示任务队列 |
| `sky jobs launch` | 启动托管任务 |
| `sky serve up` | 部署服务端点 |

## GPU 配置

### 可用加速器

```yaml
# NVIDIA GPU
accelerators: T4:1
accelerators: L4:1
accelerators: A10G:1
accelerators: L40S:1
accelerators: A100:4
accelerators: A100-80GB:8
accelerators: H100:8

# 云平台特定
accelerators: V100:4         # AWS/GCP
accelerators: TPU-v4-8       # GCP TPU
```

### GPU 降级配置

```yaml
resources:
  accelerators:
    H100: 8
    A100-80GB: 8
    A100: 8
  any_of:
    - cloud: gcp
    - cloud: aws
    - cloud: azure
```

### 抢占式实例

```yaml
resources:
  accelerators: A100:8
  use_spot: true
  spot_recovery: FAILOVER  # 抢占时自动恢复
```

## 集群管理

### 启动和执行

```bash
# 启动新集群
sky launch -c mycluster task.yaml

# 在已有集群上运行（跳过安装）
sky exec mycluster another_task.yaml

# 交互式 SSH
ssh mycluster

# 流式日志
sky logs mycluster
```

### 自动停止

```yaml
resources:
  accelerators: A100:4
  autostop:
    idle_minutes: 30
    down: true  # 终止而非停止
```

```bash
# 通过 CLI 设置自动停止
sky autostop mycluster -i 30 --down
```

### 集群状态

```bash
# 所有集群
sky status

# 详细视图
sky status -a
```

## 分布式训练

### 多节点配置

```yaml
resources:
  accelerators: A100:8

num_nodes: 4  # 4 节点 × 8 GPU = 32 GPU 总计

setup: |
  pip install torch torchvision

run: |
  torchrun \
    --nnodes=$SKYPILOT_NUM_NODES \
    --nproc_per_node=$SKYPILOT_NUM_GPUS_PER_NODE \
    --node_rank=$SKYPILOT_NODE_RANK \
    --master_addr=$(echo "$SKYPILOT_NODE_IPS" | head -n1) \
    --master_port=12355 \
    train.py
```

### 环境变量

| 变量 | 说明 |
|----------|-------------|
| `SKYPILOT_NODE_RANK` | 节点索引（0 到 num_nodes-1） |
| `SKYPILOT_NODE_IPS` | 换行分隔的 IP 地址 |
| `SKYPILOT_NUM_NODES` | 节点总数 |
| `SKYPILOT_NUM_GPUS_PER_NODE` | 每节点 GPU 数 |

### 仅主节点执行

```bash
run: |
  if [ "${SKYPILOT_NODE_RANK}" == "0" ]; then
    python orchestrate.py
  fi
```

## 托管任务

### 抢占恢复

```bash
# 启动带抢占恢复的托管任务
sky jobs launch -n my-job train.yaml
```

### 检查点

```yaml
name: training-job

file_mounts:
  /checkpoints:
    name: my-checkpoints
    store: s3
    mode: MOUNT

resources:
  accelerators: A100:8
  use_spot: true

run: |
  python train.py \
    --checkpoint-dir /checkpoints \
    --resume-from-latest
```

### 任务管理

```bash
# 列出任务
sky jobs queue

# 查看日志
sky jobs logs my-job

# 取消任务
sky jobs cancel my-job
```

## 文件挂载和存储

### 本地文件同步

```yaml
workdir: ./my-project  # 同步到 ~/sky_workdir

file_mounts:
  /data/config.yaml: ./config.yaml
  ~/.vimrc: ~/.vimrc
```

### 云存储

```yaml
file_mounts:
  # 挂载 S3 存储桶
  /datasets:
    source: s3://my-bucket/datasets
    mode: MOUNT  # 从 S3 流式读取

  # 复制 GCS 存储桶
  /models:
    source: gs://my-bucket/models
    mode: COPY  # 预取到磁盘

  # 缓存挂载（快速写入）
  /outputs:
    name: my-outputs
    store: s3
    mode: MOUNT_CACHED
```

### 存储模式

| 模式 | 说明 | 适用场景 |
|------|-------------|----------|
| `MOUNT` | 从云端流式读取 | 大数据集、读取密集 |
| `COPY` | 预取到磁盘 | 小文件、随机访问 |
| `MOUNT_CACHED` | 缓存并异步上传 | 检查点、输出 |

## Sky Serve（模型服务）

### 基础服务

```yaml
# service.yaml
service:
  readiness_probe: /health
  replica_policy:
    min_replicas: 1
    max_replicas: 10
    target_qps_per_replica: 2.0

resources:
  accelerators: A100:1

run: |
  python -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Llama-2-7b-chat-hf \
    --port 8000
```

```bash
# 部署
sky serve up -n my-service service.yaml

# 检查状态
sky serve status

# 获取端点
sky serve status my-service
```

### 自动扩缩容策略

```yaml
service:
  replica_policy:
    min_replicas: 1
    max_replicas: 10
    target_qps_per_replica: 2.0
    upscale_delay_seconds: 60
    downscale_delay_seconds: 300
  load_balancing_policy: round_robin
```

## 成本优化

### 自动云选择

```yaml
# SkyPilot 自动寻找最便宜的选项
resources:
  accelerators: A100:8
  # 不指定云 - 自动选择最便宜的
```

```bash
# 显示优化器决策
sky launch task.yaml --dryrun
```

### 云偏好设置

```yaml
resources:
  accelerators: A100:8
  any_of:
    - cloud: gcp
      region: us-central1
    - cloud: aws
      region: us-east-1
    - cloud: azure
```

### 环境变量

```yaml
envs:
  HF_TOKEN: $HF_TOKEN  # 从本地环境继承
  WANDB_API_KEY: $WANDB_API_KEY

# 或使用密钥
secrets:
  - HF_TOKEN
  - WANDB_API_KEY
```

## 常用工作流

### 工作流 1：带检查点的微调

```yaml
name: llm-finetune

file_mounts:
  /checkpoints:
    name: finetune-checkpoints
    store: s3
    mode: MOUNT_CACHED

resources:
  accelerators: A100:8
  use_spot: true

setup: |
  pip install transformers accelerate

run: |
  python train.py \
    --checkpoint-dir /checkpoints \
    --resume
```

### 工作流 2：超参数搜索

```yaml
name: hp-sweep-${RUN_ID}

envs:
  RUN_ID: 0
  LEARNING_RATE: 1e-4
  BATCH_SIZE: 32

resources:
  accelerators: A100:1
  use_spot: true

run: |
  python train.py \
    --lr $LEARNING_RATE \
    --batch-size $BATCH_SIZE \
    --run-id $RUN_ID
```

```bash
# 启动多个任务
for i in {1..10}; do
  sky jobs launch sweep.yaml \
    --env RUN_ID=$i \
    --env LEARNING_RATE=$(python -c "import random; print(10**random.uniform(-5,-3))")
done
```

## 调试

```bash
# SSH 连接集群
ssh mycluster

# 查看日志
sky logs mycluster

# 检查任务队列
sky queue mycluster

# 查看托管任务日志
sky jobs logs my-job
```

## 常见问题

| 问题 | 解决方案 |
|-------|----------|
| 配额超限 | 申请配额提升，尝试其他区域 |
| 抢占式实例被回收 | 使用 `sky jobs launch` 自动恢复 |
| 文件同步慢 | 对输出使用 `MOUNT_CACHED` 模式 |
| GPU 不可用 | 使用 `any_of` 配置降级云 |

## 参考资料

- **[高级用法](references/advanced-usage.md)** - 多云、优化、生产模式
- **[故障排除](references/troubleshooting.md)** - 常见问题和解决方案

## 资源

- **文档**: https://docs.skypilot.co
- **GitHub**: https://github.com/skypilot-org/skypilot
- **Slack**: https://slack.skypilot.co
- **示例**: https://github.com/skypilot-org/skypilot/tree/master/examples
