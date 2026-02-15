# SkyPilot 高级用法指南

## 多云策略

### 云选择模式

```yaml
# 按顺序优先选择特定云
resources:
  accelerators: A100:8
  any_of:
    - cloud: gcp
      region: us-central1
    - cloud: aws
      region: us-west-2
    - cloud: azure
      region: westus2
```

### 通配符区域

```yaml
resources:
  cloud: aws
  region: us-*  # 任何美国区域
  accelerators: A100:8
```

### Kubernetes + 云回退

```yaml
resources:
  accelerators: A100:8
  any_of:
    - cloud: kubernetes
    - cloud: aws
    - cloud: gcp
```

## 高级资源配置

### 实例类型约束

```yaml
resources:
  instance_type: p4d.24xlarge  # 特定实例
  # 或
  cpus: 32+
  memory: 128+
  accelerators: A100:8
```

### 磁盘配置

```yaml
resources:
  disk_size: 500  # GB
  disk_tier: best  # low, medium, high, ultra, best
```

### 网络层级

```yaml
resources:
  network_tier: best  # 高性能网络
```

## 生产托管任务

### 任务配置

```yaml
name: production-training

resources:
  accelerators: H100:8
  use_spot: true
  spot_recovery: FAILOVER

# 重试配置
max_restarts_on_errors: 3
```

### 控制器扩展

对于大规模部署（数百个任务）：

```bash
# 增加控制器内存
sky jobs launch --controller-resources memory=32
```

### 静态凭证

为控制器使用不过期的凭证：

```bash
# AWS：使用 IAM 角色或长期访问密钥
# GCP：使用服务账号 JSON 密钥
# Azure：使用服务主体
```

## 高级文件挂载

### Git 仓库工作目录

```yaml
workdir:
  url: https://github.com/user/repo.git
  ref: main
  # 对于私有仓库，设置 GIT_TOKEN 环境变量
```

### 多个存储后端

```yaml
file_mounts:
  /data/s3:
    source: s3://my-bucket/data
    mode: MOUNT

  /data/gcs:
    source: gs://my-bucket/data
    mode: MOUNT

  /outputs:
    name: training-outputs
    store: s3
    mode: MOUNT_CACHED
```

### Rsync 排除模式

```yaml
workdir: .

# 使用 .skyignore 或 .gitignore 进行排除
```

创建 `.skyignore`:
```
__pycache__/
*.pyc
.git/
.env
node_modules/
```

## 分布式训练模式

### PyTorch DDP

```yaml
num_nodes: 4

resources:
  accelerators: A100:8

run: |
  torchrun \
    --nnodes=$SKYPILOT_NUM_NODES \
    --nproc_per_node=$SKYPILOT_NUM_GPUS_PER_NODE \
    --node_rank=$SKYPILOT_NODE_RANK \
    --master_addr=$(echo "$SKYPILOT_NODE_IPS" | head -n1) \
    --master_port=12355 \
    train.py
```

### DeepSpeed

```yaml
num_nodes: 4

resources:
  accelerators: A100:8

setup: |
  pip install deepspeed

run: |
  # 创建 hostfile
  echo "$SKYPILOT_NODE_IPS" | awk '{print $1 " slots=8"}' > /tmp/hostfile

  deepspeed --hostfile=/tmp/hostfile \
    --num_nodes=$SKYPILOT_NUM_NODES \
    --num_gpus=$SKYPILOT_NUM_GPUS_PER_NODE \
    train.py --deepspeed ds_config.json
```

### Ray Train

```yaml
num_nodes: 4

resources:
  accelerators: A100:8

run: |
  # 头节点启动 Ray head
  if [ "${SKYPILOT_NODE_RANK}" == "0" ]; then
    ray start --head --port=6379
    # 等待 worker
    sleep 30
    python train_ray.py
  else
    ray start --address=$(echo "$SKYPILOT_NODE_IPS" | head -n1):6379
  fi
```

## Sky Serve 高级用法

### 多副本服务

```yaml
service:
  readiness_probe:
    path: /health
    initial_delay_seconds: 60
    period_seconds: 10

  replica_policy:
    min_replicas: 2
    max_replicas: 20
    target_qps_per_replica: 5.0
    upscale_delay_seconds: 60
    downscale_delay_seconds: 300

  load_balancing_policy: round_robin  # 或 least_connections
```

### 蓝绿部署

```bash
# 部署新版本
sky serve up -n my-service-v2 service_v2.yaml

# 测试新版本
curl https://my-service-v2.skypilot.cloud/health

# 切换流量（更新 DNS/负载均衡器）
# 然后终止旧版本
sky serve down my-service-v1
```

### 带多个加速器选项的服务

```yaml
service:
  replica_policy:
    min_replicas: 1
    max_replicas: 5

resources:
  accelerators:
    L40S: 1
    A100: 1
    A10G: 1
  any_of:
    - cloud: aws
    - cloud: gcp
```

## 成本优化

### 竞价实例策略

```yaml
resources:
  accelerators: A100:8
  use_spot: true
  spot_recovery: FAILOVER  # 或 FAILOVER_NO_WAIT

# 对于竞价任务始终使用检查点
file_mounts:
  /checkpoints:
    name: spot-checkpoints
    store: s3
    mode: MOUNT_CACHED
```

### 预留实例提示

```yaml
resources:
  accelerators: A100:8
  # SkyPilot 在成本计算中考虑预留实例
```

### 预算约束

```bash
# 试运行以查看成本估算
sky launch task.yaml --dryrun

# 设置最大集群成本（未来功能）
# sky launch task.yaml --max-cost-per-hour 50
```

## Kubernetes 集成

### 使用现有集群

```bash
# 配置 kubeconfig
export KUBECONFIG=~/.kube/config

# 验证
sky check kubernetes
```

### Pod 配置

```yaml
resources:
  cloud: kubernetes
  accelerators: A100:1

config:
  kubernetes:
    pod_config:
      spec:
        runtimeClassName: nvidia
        tolerations:
          - key: "nvidia.com/gpu"
            operator: "Exists"
            effect: "NoSchedule"
```

### 多集群

```yaml
resources:
  any_of:
    - cloud: kubernetes
      infra: cluster1
    - cloud: kubernetes
      infra: cluster2
    - cloud: aws
```

## API 服务器部署

### 团队设置

```bash
# 启动 API 服务器
sky api serve --host 0.0.0.0 --port 8000

# 连接客户端
sky api login --endpoint https://your-server:8000
```

### 身份验证

```bash
# 创建服务账号
sky api create-service-account my-service

# 在 CI/CD 中使用令牌
export SKYPILOT_API_TOKEN=...
sky launch task.yaml
```

## 高级 CLI 模式

### 并行集群操作

```bash
# 并行启动多个集群
for i in {1..10}; do
  sky launch -c cluster-$i task.yaml --detach &
done
wait
```

### 批量任务提交

```bash
# 提交多个任务
for config in configs/*.yaml; do
  name=$(basename $config .yaml)
  sky jobs launch -n $name $config
done

# 监控所有任务
sky jobs queue
```

### 条件执行

```yaml
run: |
  # 仅在头节点运行
  if [ "${SKYPILOT_NODE_RANK}" == "0" ]; then
    python main.py
  else
    python worker.py
  fi
```

## 环境管理

### 环境变量

```yaml
envs:
  WANDB_PROJECT: my-project
  HF_TOKEN: $HF_TOKEN  # 从本地继承
  CUDA_VISIBLE_DEVICES: "0,1,2,3"

# 密钥（在日志中隐藏）
secrets:
  - WANDB_API_KEY
  - HF_TOKEN
```

### 配置覆盖

```yaml
config:
  # 覆盖全局配置
  jobs:
    controller:
      resources:
        memory: 32
```

## 监控和可观测性

### 日志流式传输

```bash
# 流式传输日志
sky logs mycluster

# 跟踪特定任务
sky logs mycluster 1

# 托管任务日志
sky jobs logs my-job --follow
```

### 与 W&B/MLflow 集成

```yaml
envs:
  WANDB_API_KEY: $WANDB_API_KEY
  WANDB_PROJECT: my-project

run: |
  wandb login $WANDB_API_KEY
  python train.py --wandb
```

## 调试

### SSH 访问

```bash
# SSH 到头节点
ssh mycluster

# SSH 到 worker 节点
ssh mycluster-worker1

# 端口转发
ssh -L 8080:localhost:8080 mycluster
```

### 交互式调试

```bash
# 启动交互式集群
sky launch -c debug --gpus A100:1

# SSH 并调试
ssh debug
```

### 任务检查

```bash
# 查看任务队列
sky queue mycluster

# 取消特定任务
sky cancel mycluster 1

# 查看任务详情
sky logs mycluster 1
```
