# SkyPilot 故障排除指南

## 安装问题

### 云凭证未找到

**错误**: `sky check` 显示云被禁用

**解决方案**:
```bash
# AWS
aws configure
# 验证: aws sts get-caller-identity

# GCP
gcloud auth application-default login
# 验证: gcloud auth list

# Azure
az login
az account set -s <subscription-id>

# Kubernetes
export KUBECONFIG=~/.kube/config
kubectl get nodes

# 配置后重新检查
sky check
```

### 权限错误

**错误**: `PermissionError` 或 `AccessDenied`

**解决方案**:
```bash
# AWS：确保 IAM 权限包括 EC2、S3、IAM
# 所需策略: AmazonEC2FullAccess, AmazonS3FullAccess, IAMFullAccess

# GCP：确保角色包括 Compute Admin、Storage Admin
gcloud projects add-iam-policy-binding PROJECT_ID \
  --member="user:email@example.com" \
  --role="roles/compute.admin"

# Azure：确保订阅上有 Contributor 角色
az role assignment create \
  --assignee email@example.com \
  --role Contributor \
  --scope /subscriptions/SUBSCRIPTION_ID
```

## 集群启动问题

### 配额超限

**错误**: `Quota exceeded for resource`

**解决方案**:
```yaml
# 尝试不同区域
resources:
  accelerators: A100:8
  any_of:
    - cloud: gcp
      region: us-west1
    - cloud: gcp
      region: europe-west4
    - cloud: aws
      region: us-east-1

# 或从云提供商请求增加配额
```

```bash
# 启动前检查配额
sky show-gpus --cloud gcp
```

### GPU 不可用

**错误**: `No resources available in region`

**解决方案**:
```yaml
# 使用回退加速器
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

```bash
# 检查 GPU 可用性
sky show-gpus A100
sky show-gpus --cloud aws
```

### 实例类型未找到

**错误**: `Instance type 'xyz' not found`

**解决方案**:
```yaml
# 让 SkyPilot 自动选择实例
resources:
  accelerators: A100:8
  cpus: 96+
  memory: 512+
  # 除非必要，否则不指定 instance_type
```

### 集群卡在 INIT 状态

**错误**: 集群停留在 INIT 状态

**解决方案**:
```bash
# 检查集群日志
sky logs mycluster --status

# SSH 并手动检查
ssh mycluster
journalctl -u sky-supervisor

# 终止并重试
sky down mycluster
sky launch -c mycluster task.yaml
```

## 设置命令问题

### 设置脚本失败

**错误**: 设置命令在配置期间失败

**解决方案**:
```yaml
# 添加错误处理和重试
setup: |
  set -e  # 出错时退出

  # 重试 pip 安装
  for i in {1..3}; do
    pip install torch transformers && break
    echo "重试 $i..."
    sleep 10
  done

  # 验证安装
  python -c "import torch; print(torch.__version__)"
```

### Conda 环境问题

**错误**: Conda 未找到或环境问题

**解决方案**:
```yaml
setup: |
  # 为 bash 初始化 conda
  source ~/.bashrc

  # 或使用完整路径
  ~/miniconda3/bin/conda create -n myenv python=3.10 -y
  ~/miniconda3/bin/conda activate myenv
```

### CUDA 版本不匹配

**错误**: `CUDA driver version is insufficient`

**解决方案**:
```yaml
setup: |
  # 安装特定 CUDA 版本
  pip install torch==2.1.0+cu121 -f https://download.pytorch.org/whl/torch_stable.html

  # 验证 CUDA
  python -c "import torch; print(torch.cuda.is_available())"
```

## 分布式训练问题

### 节点无法通信

**错误**: 节点间连接被拒绝

**解决方案**:
```yaml
run: |
  # 调试：打印所有节点 IP
  echo "所有节点: $SKYPILOT_NODE_IPS"
  echo "我的 rank: $SKYPILOT_NODE_RANK"

  # 等待所有节点就绪
  sleep 30

  # 使用正确的主节点地址
  MASTER_ADDR=$(echo "$SKYPILOT_NODE_IPS" | head -n1)
  echo "主节点: $MASTER_ADDR"
```

### torchrun 失败

**错误**: `torch.distributed` 错误

**解决方案**:
```yaml
run: |
  # 确保环境变量正确
  export NCCL_DEBUG=INFO
  export NCCL_IB_DISABLE=1  # 如果有 InfiniBand 问题，尝试此设置

  torchrun \
    --nnodes=$SKYPILOT_NUM_NODES \
    --nproc_per_node=$SKYPILOT_NUM_GPUS_PER_NODE \
    --node_rank=$SKYPILOT_NODE_RANK \
    --master_addr=$(echo "$SKYPILOT_NODE_IPS" | head -n1) \
    --master_port=12355 \
    --rdzv_backend=c10d \
    train.py
```

### DeepSpeed hostfile 错误

**错误**: `Invalid hostfile` 或连接错误

**解决方案**:
```yaml
run: |
  # 创建正确的 hostfile
  echo "$SKYPILOT_NODE_IPS" | while read ip; do
    echo "$ip slots=$SKYPILOT_NUM_GPUS_PER_NODE"
  done > /tmp/hostfile

  cat /tmp/hostfile  # 调试

  deepspeed --hostfile=/tmp/hostfile train.py
```

## 文件挂载问题

### 挂载失败

**错误**: `Failed to mount storage`

**解决方案**:
```yaml
# 验证存储桶存在且凭证有效
file_mounts:
  /data:
    source: s3://my-bucket/data
    mode: MOUNT

# 检查存储桶访问
# aws s3 ls s3://my-bucket/
```

### 文件访问缓慢

**问题**: 从挂载读取非常慢

**解决方案**:
```yaml
# 对小数据集使用 COPY 模式
file_mounts:
  /data:
    source: s3://bucket/data
    mode: COPY  # 预取到本地磁盘

# 对输出使用 MOUNT_CACHED
file_mounts:
  /outputs:
    name: outputs
    store: s3
    mode: MOUNT_CACHED  # 缓存写入
```

### 存储未持久化

**错误**: 集群重启后数据丢失

**解决方案**:
```yaml
# 使用命名存储（跨集群持久化）
file_mounts:
  /persistent:
    name: my-persistent-storage
    store: s3
    mode: MOUNT

# ~/sky_workdir 中的数据不会持久化
# 始终使用 file_mounts 存放持久数据
```

## 托管任务问题

### 任务持续失败

**错误**: 任务失败且不恢复

**解决方案**:
```yaml
# 启用竞价实例恢复
resources:
  use_spot: true
  spot_recovery: FAILOVER

# 添加重试逻辑
max_restarts_on_errors: 5

# 实现检查点
run: |
  python train.py \
    --checkpoint-dir /checkpoints \
    --resume-from-latest
```

### 任务卡在待处理状态

**错误**: 任务停留在 PENDING 状态

**解决方案**:
```bash
# 检查任务控制器状态
sky jobs controller status

# 查看控制器日志
sky jobs controller logs

# 如需要，重启控制器
sky jobs controller restart
```

### 检查点未恢复

**错误**: 训练从头开始

**解决方案**:
```yaml
file_mounts:
  /checkpoints:
    name: training-checkpoints
    store: s3
    mode: MOUNT_CACHED

run: |
  # 检查现有检查点
  if [ -d "/checkpoints/latest" ]; then
    RESUME_FLAG="--resume /checkpoints/latest"
  else
    RESUME_FLAG=""
  fi

  python train.py $RESUME_FLAG --checkpoint-dir /checkpoints
```

## Sky Serve 问题

### 服务不可访问

**错误**: 无法访问服务端点

**解决方案**:
```bash
# 检查服务状态
sky serve status my-service

# 查看副本日志
sky serve logs my-service

# 检查就绪探针
sky serve status my-service --endpoint
```

### 副本持续崩溃

**错误**: 副本未通过健康检查

**解决方案**:
```yaml
service:
  readiness_probe:
    path: /health
    initial_delay_seconds: 120  # 对于慢模型加载增加此值
    period_seconds: 30
    timeout_seconds: 10

run: |
  # 确保健康端点存在
  python -c "
  from fastapi import FastAPI
  app = FastAPI()

  @app.get('/health')
  def health():
      return {'status': 'ok'}
  "
```

### 自动扩缩容不工作

**问题**: 服务不进行扩缩容

**解决方案**:
```yaml
service:
  replica_policy:
    min_replicas: 1
    max_replicas: 10
    target_qps_per_replica: 2.0
    upscale_delay_seconds: 30   # 更快扩容
    downscale_delay_seconds: 60  # 更快缩容

# 监控指标
# sky serve status my-service
```

## SSH 和访问问题

### 无法 SSH 到集群

**错误**: `Connection refused` 或超时

**解决方案**:
```bash
# 验证集群正在运行
sky status

# 尝试带详细输出
ssh -v mycluster

# 检查 SSH 密钥
ls -la ~/.ssh/sky-key*

# 如需要，重新生成 SSH 密钥
sky launch -c test --dryrun  # 重新生成密钥
```

### 端口转发失败

**错误**: 无法转发端口

**解决方案**:
```bash
# 正确语法
ssh -L 8080:localhost:8080 mycluster

# 对于 Jupyter
ssh -L 8888:localhost:8888 mycluster

# 多个端口
ssh -L 8080:localhost:8080 -L 6006:localhost:6006 mycluster
```

## 成本和计费问题

### 意外费用

**问题**: 成本高于预期

**解决方案**:
```bash
# 始终终止未使用的集群
sky down --all

# 设置自动停止
sky autostop mycluster -i 30 --down

# 使用竞价实例
resources:
  use_spot: true
```

### 竞价实例被抢占

**错误**: 实例意外终止

**解决方案**:
```yaml
# 使用托管任务进行自动恢复
# sky jobs launch 而不是 sky launch

resources:
  use_spot: true
  spot_recovery: FAILOVER  # 自动故障转移到其他区域/云

# 使用竞价时始终频繁检查点
```

## 调试命令

### 查看集群状态

```bash
# 集群状态
sky status
sky status -a  # 显示所有详情

# 集群资源
sky show-gpus

# 云凭证
sky check
```

### 查看日志

```bash
# 任务日志
sky logs mycluster
sky logs mycluster 1  # 特定任务

# 托管任务日志
sky jobs logs my-job
sky jobs logs my-job --follow

# 服务日志
sky serve logs my-service
```

### 检查集群

```bash
# SSH 到集群
ssh mycluster

# 检查 GPU 状态
nvidia-smi

# 检查进程
ps aux | grep python

# 检查磁盘空间
df -h
```

## 常见错误消息

| 错误 | 原因 | 解决方案 |
|-------|-------|----------|
| `No launchable resources` | 无可用实例 | 尝试不同区域/云 |
| `Quota exceeded` | 云配额限制 | 请求增加或使用不同云 |
| `Setup failed` | 脚本错误 | 检查日志，添加错误处理 |
| `Connection refused` | 网络/防火墙 | 检查安全组，等待初始化 |
| `CUDA OOM` | GPU 内存不足 | 使用更大 GPU 或减小批大小 |
| `Spot preempted` | 竞价实例被回收 | 使用托管任务进行自动恢复 |
| `Mount failed` | 存储访问问题 | 检查凭证和存储桶是否存在 |

## 获取帮助

1. **文档**: https://docs.skypilot.co
2. **GitHub Issues**: https://github.com/skypilot-org/skypilot/issues
3. **Slack**: https://slack.skypilot.co
4. **示例**: https://github.com/skypilot-org/skypilot/tree/master/examples

### 报告问题

请包含：
- SkyPilot 版本: `sky --version`
- Python 版本: `python --version`
- 云提供商和区域
- 完整错误回溯
- 任务 YAML（已清理敏感信息）
- `sky check` 的输出
