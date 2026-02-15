# Ray Train 多节点设置

## Ray 集群架构

Ray Train 运行在 **Ray 集群** 上，包含一个头节点和多个工作节点。

**组件**：
- **头节点**：协调工作进程，运行调度
- **工作节点**：执行训练任务
- **对象存储**：节点间共享内存（使用 Apache Arrow/Plasma）

## 本地多节点设置

### 手动集群设置

**头节点**：
```bash
# 启动 Ray 头节点
ray start --head --port=6379 --dashboard-host=0.0.0.0

# 输出：
# Started Ray on this node with:
#   - Head node IP: 192.168.1.100
#   - Dashboard: http://192.168.1.100:8265
```

**工作节点**：
```bash
# 连接到头节点
ray start --address=192.168.1.100:6379

# 输出：
# Started Ray on this node.
# Connected to Ray cluster.
```

**训练脚本**：
```python
import ray
from ray.train.torch import TorchTrainer
from ray.train import ScalingConfig

# 连接到集群
ray.init(address='auto')  # 自动检测集群

# 跨所有节点训练
trainer = TorchTrainer(
    train_func,
    scaling_config=ScalingConfig(
        num_workers=16,  # 所有节点的工作进程总数
        use_gpu=True,
        placement_strategy="SPREAD"  # 跨节点分散
    )
)

result = trainer.fit()
```

### 检查集群状态

```bash
# 查看集群状态
ray status

# 输出：
# ======== Cluster Status ========
# Nodes: 4
# Total CPUs: 128
# Total GPUs: 32
# Total memory: 512 GB
```

**Python API**：
```python
import ray

ray.init(address='auto')

# 获取集群资源
print(ray.cluster_resources())
# {'CPU': 128.0, 'GPU': 32.0, 'memory': 549755813888, 'node:192.168.1.100': 1.0, ...}

# 获取可用资源
print(ray.available_resources())
```

## 云部署

### AWS EC2 集群

**集群配置**（`cluster.yaml`）：
```yaml
cluster_name: ray-train-cluster

max_workers: 3  # 3 个工作节点

provider:
  type: aws
  region: us-west-2
  availability_zone: us-west-2a

auth:
  ssh_user: ubuntu

head_node_type: head_node
available_node_types:
  head_node:
    node_config:
      InstanceType: p3.2xlarge  # V100 GPU
      ImageId: ami-0a2363a9cff180a64  # Deep Learning AMI
    resources: {"CPU": 8, "GPU": 1}
    min_workers: 0
    max_workers: 0

  worker_node:
    node_config:
      InstanceType: p3.8xlarge  # 4× V100
      ImageId: ami-0a2363a9cff180a64
    resources: {"CPU": 32, "GPU": 4}
    min_workers: 3
    max_workers: 3

setup_commands:
  - pip install -U ray[train] torch transformers

head_setup_commands:
  - pip install -U "ray[default]"
```

**启动集群**：
```bash
# 启动集群
ray up cluster.yaml

# SSH 到头节点
ray attach cluster.yaml

# 运行训练
python train.py

# 关闭
ray down cluster.yaml
```

**自动提交作业**：
```bash
# 从本地机器提交作业
ray job submit \
  --address http://<head-node-ip>:8265 \
  --working-dir . \
  -- python train.py
```

### GCP 集群

**集群配置**（`gcp-cluster.yaml`）：
```yaml
cluster_name: ray-train-gcp

provider:
  type: gcp
  region: us-central1
  availability_zone: us-central1-a
  project_id: my-project-id

auth:
  ssh_user: ubuntu

head_node_type: head_node
available_node_types:
  head_node:
    node_config:
      machineType: n1-standard-8
      disks:
        - boot: true
          autoDelete: true
          type: PERSISTENT
          initializeParams:
            diskSizeGb: 50
            sourceImage: projects/deeplearning-platform-release/global/images/family/pytorch-latest-gpu
      guestAccelerators:
        - acceleratorType: nvidia-tesla-v100
          acceleratorCount: 1
    resources: {"CPU": 8, "GPU": 1}

  worker_node:
    node_config:
      machineType: n1-highmem-16
      disks:
        - boot: true
          autoDelete: true
          type: PERSISTENT
          initializeParams:
            diskSizeGb: 100
            sourceImage: projects/deeplearning-platform-release/global/images/family/pytorch-latest-gpu
      guestAccelerators:
        - acceleratorType: nvidia-tesla-v100
          acceleratorCount: 4
    resources: {"CPU": 16, "GPU": 4}
    min_workers: 2
    max_workers: 10

setup_commands:
  - pip install -U ray[train] torch transformers
```

**启动**：
```bash
ray up gcp-cluster.yaml --yes
```

### Azure 集群

**集群配置**（`azure-cluster.yaml`）：
```yaml
cluster_name: ray-train-azure

provider:
  type: azure
  location: eastus
  resource_group: ray-cluster-rg
  subscription_id: xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx

auth:
  ssh_user: ubuntu
  ssh_private_key: ~/.ssh/id_rsa

head_node_type: head_node
available_node_types:
  head_node:
    node_config:
      azure_arm_parameters:
        vmSize: Standard_NC6  # K80 GPU
        imagePublisher: microsoft-dsvm
        imageOffer: ubuntu-1804
        imageSku: 1804-gen2
        imageVersion: latest
    resources: {"CPU": 6, "GPU": 1}

  worker_node:
    node_config:
      azure_arm_parameters:
        vmSize: Standard_NC24  # 4× K80
        imagePublisher: microsoft-dsvm
        imageOffer: ubuntu-1804
        imageSku: 1804-gen2
        imageVersion: latest
    resources: {"CPU": 24, "GPU": 4}
    min_workers: 2
    max_workers: 10
```

## Kubernetes 部署

### KubeRay Operator

**安装 KubeRay**：
```bash
# 添加 Helm 仓库
helm repo add kuberay https://ray-project.github.io/kuberay-helm/

# 安装 operator
helm install kuberay-operator kuberay/kuberay-operator --version 0.6.0
```

**RayCluster 清单**（`ray-cluster.yaml`）：
```yaml
apiVersion: ray.io/v1alpha1
kind: RayCluster
metadata:
  name: ray-train-cluster
spec:
  rayVersion: '2.40.0'
  headGroupSpec:
    rayStartParams:
      dashboard-host: '0.0.0.0'
    template:
      spec:
        containers:
        - name: ray-head
          image: rayproject/ray:2.40.0-py310-gpu
          resources:
            limits:
              cpu: "8"
              memory: "32Gi"
              nvidia.com/gpu: "1"
            requests:
              cpu: "8"
              memory: "32Gi"
              nvidia.com/gpu: "1"
          ports:
          - containerPort: 6379
            name: gcs-server
          - containerPort: 8265
            name: dashboard
          - containerPort: 10001
            name: client

  workerGroupSpecs:
  - replicas: 4
    minReplicas: 2
    maxReplicas: 10
    groupName: gpu-workers
    rayStartParams: {}
    template:
      spec:
        containers:
        - name: ray-worker
          image: rayproject/ray:2.40.0-py310-gpu
          resources:
            limits:
              cpu: "16"
              memory: "64Gi"
              nvidia.com/gpu: "4"
            requests:
              cpu: "16"
              memory: "64Gi"
              nvidia.com/gpu: "4"
```

**部署**：
```bash
kubectl apply -f ray-cluster.yaml

# 检查状态
kubectl get rayclusters

# 访问仪表板
kubectl port-forward service/ray-train-cluster-head-svc 8265:8265
# 打开 http://localhost:8265
```

**提交训练作业**：
```bash
# 端口转发 Ray 客户端端口
kubectl port-forward service/ray-train-cluster-head-svc 10001:10001

# 从本地机器提交
RAY_ADDRESS="ray://localhost:10001" python train.py
```

## SLURM 集成

### SLURM 作业脚本

**启动 Ray 集群**（`ray_cluster.sh`）：
```bash
#!/bin/bash
#SBATCH --job-name=ray-train
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --time=24:00:00
#SBATCH --output=ray_train_%j.out

# 加载模块
module load cuda/11.8
module load python/3.10

# 激活环境
source ~/venv/bin/activate

# 获取头节点
head_node=$(hostname)
head_node_ip=$(hostname -I | awk '{print $1}')

# 在第一个节点启动 Ray 头节点
if [ "$SLURM_NODEID" -eq 0 ]; then
    echo "在 $head_node_ip 启动 Ray 头节点"
    ray start --head --node-ip-address=$head_node_ip \
      --port=6379 \
      --dashboard-host=0.0.0.0 \
      --num-cpus=$SLURM_CPUS_PER_TASK \
      --num-gpus=$SLURM_GPUS_ON_NODE \
      --block &
    sleep 10
fi

# 在其他节点启动 Ray 工作节点
if [ "$SLURM_NODEID" -ne 0 ]; then
    echo "启动 Ray 工作节点"
    ray start --address=$head_node_ip:6379 \
      --num-cpus=$SLURM_CPUS_PER_TASK \
      --num-gpus=$SLURM_GPUS_ON_NODE \
      --block &
fi

sleep 5

# 仅在头节点运行训练
if [ "$SLURM_NODEID" -eq 0 ]; then
    echo "运行训练..."
    python train.py --address=$head_node_ip:6379
fi

# 等待所有进程
wait
```

**提交作业**：
```bash
sbatch ray_cluster.sh
```

**训练脚本**（`train.py`）：
```python
import argparse
import ray
from ray.train.torch import TorchTrainer
from ray.train import ScalingConfig

def main(args):
    # 连接到 Ray 集群
    ray.init(address=args.address)

    # 跨所有 SLURM 节点训练
    trainer = TorchTrainer(
        train_func,
        scaling_config=ScalingConfig(
            num_workers=32,  # 4 节点 × 8 GPU
            use_gpu=True,
            placement_strategy="SPREAD"
        )
    )

    result = trainer.fit()
    print(f"训练完成：{result.metrics}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--address', required=True)
    args = parser.parse_args()
    main(args)
```

## 自动伸缩

### 启用自动伸缩

**带自动伸缩的集群配置**：
```yaml
cluster_name: ray-autoscale

max_workers: 10  # 最大工作节点数

idle_timeout_minutes: 5  # 5 分钟后关闭空闲工作节点

provider:
  type: aws
  region: us-west-2

available_node_types:
  worker_node:
    min_workers: 2  # 始终保持 2 个工作节点
    max_workers: 10  # 最多扩展到 10 个
    resources: {"CPU": 32, "GPU": 4}
    node_config:
      InstanceType: p3.8xlarge
```

**带自动伸缩的训练**：
```python
from ray.train.torch import TorchTrainer
from ray.train import ScalingConfig, RunConfig

# 请求资源，Ray 自动伸缩器根据需要添加节点
trainer = TorchTrainer(
    train_func,
    scaling_config=ScalingConfig(
        num_workers=40,  # Ray 将自动伸缩到 10 个节点（40 GPU）
        use_gpu=True,
        trainer_resources={"CPU": 0}  # Trainer 不需要资源
    ),
    run_config=RunConfig(
        name="autoscale-training",
        storage_path="s3://my-bucket/ray-results"
    )
)

result = trainer.fit()
```

## 网络配置

### 防火墙规则

**所需端口**：
- **6379**：Ray GCS（全局控制存储）
- **8265**：Ray 仪表板
- **10001**：Ray 客户端
- **8000-9000**：工作进程通信（可配置）

**AWS 安全组**：
```bash
# 在集群内允许 Ray 端口
aws ec2 authorize-security-group-ingress \
  --group-id sg-xxxxx \
  --source-group sg-xxxxx \
  --protocol tcp \
  --port 6379

aws ec2 authorize-security-group-ingress \
  --group-id sg-xxxxx \
  --source-group sg-xxxxx \
  --protocol tcp \
  --port 8000-9000
```

### 高性能网络

**启用 InfiniBand/RDMA**（本地部署）：
```bash
# 设置 Ray 使用特定网络接口
export RAY_BACKEND_LOG_LEVEL=debug
export NCCL_SOCKET_IFNAME=ib0  # InfiniBand 接口
export NCCL_IB_DISABLE=0       # 启用 InfiniBand

ray start --head --node-ip-address=$(ip addr show ib0 | grep 'inet ' | awk '{print $2}' | cut -d/ -f1)
```

**AWS 增强网络**：
```yaml
# 使用 ENA（弹性网络适配器）
worker_node:
  node_config:
    InstanceType: p3dn.24xlarge  # 100 Gbps 网络
    EbsOptimized: true
    NetworkInterfaces:
      - DeviceIndex: 0
        DeleteOnTermination: true
        InterfaceType: ena  # 增强网络
```

## 监控和调试

### Ray 仪表板

**访问仪表板**：
```bash
# 本地：http://localhost:8265
# 远程：http://<head-node-ip>:8265

# SSH 隧道安全访问
ssh -L 8265:localhost:8265 user@<head-node-ip>
```

**仪表板功能**：
- 集群利用率（CPU、GPU、内存）
- 运行中的任务和 actor
- 对象存储使用情况
- 日志和错误

### 集群日志

**查看日志**：
```bash
# 头节点日志
tail -f /tmp/ray/session_latest/logs/monitor.log

# 工作节点日志
tail -f /tmp/ray/session_latest/logs/raylet.log

# 所有日志
ray logs
```

**Python 日志**：
```python
import logging

logger = logging.getLogger("ray")
logger.setLevel(logging.DEBUG)

# 在训练函数中
def train_func(config):
    logger.info(f"工作进程 {ray.get_runtime_context().get_worker_id()} 启动")
    # 训练...
```

## 最佳实践

### 1. 放置策略

```python
# PACK：将工作进程打包到较少节点（更有利于通信）
ScalingConfig(num_workers=16, placement_strategy="PACK")

# SPREAD：分散到各节点（更有利于容错）
ScalingConfig(num_workers=16, placement_strategy="SPREAD")

# STRICT_SPREAD：每个节点恰好一个工作进程
ScalingConfig(num_workers=4, placement_strategy="STRICT_SPREAD")
```

### 2. 资源分配

```python
# 为每个工作进程预留资源
ScalingConfig(
    num_workers=8,
    use_gpu=True,
    resources_per_worker={"CPU": 8, "GPU": 1},  # 显式分配
    trainer_resources={"CPU": 2}  # 为 trainer 预留
)
```

### 3. 容错

```python
from ray.train import RunConfig, FailureConfig

trainer = TorchTrainer(
    train_func,
    run_config=RunConfig(
        failure_config=FailureConfig(
            max_failures=3  # 工作进程失败时最多重试 3 次
        )
    )
)
```

## 资源

- Ray 集群启动器：https://docs.ray.io/en/latest/cluster/getting-started.html
- KubeRay：https://docs.ray.io/en/latest/cluster/kubernetes/index.html
- SLURM：https://docs.ray.io/en/latest/cluster/vms/user-guides/launching-clusters/slurm.html
- 自动伸缩：https://docs.ray.io/en/latest/cluster/vms/user-guides/configuring-autoscaling.html
