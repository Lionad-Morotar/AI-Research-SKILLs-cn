# 执行后端

NeMo Evaluator 支持三种执行后端：Local（Docker）、Slurm（HPC）和 Lepton（云）。每种后端实现相同接口但有不同的配置要求。

## 后端架构

```
┌─────────────────────────────────────────────────────────────┐
│                    nemo-evaluator-launcher                   │
│                                                              │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐       │
│  │ LocalExecutor │  │ SlurmExecutor │  │ LeptonExecutor│     │
│  │   (Docker)    │  │   (SSH+sbatch)│  │  (Cloud API)  │     │
│  └──────────────┘  └──────────────┘  └──────────────┘       │
│           │                │                 │               │
└───────────┼────────────────┼─────────────────┼───────────────┘
            │                │                 │
            ▼                ▼                 ▼
       ┌─────────┐    ┌───────────┐    ┌────────────┐
       │ Docker  │    │  Slurm    │    │  Lepton AI │
       │ Engine  │    │  Cluster  │    │  Platform  │
       └─────────┘    └───────────┘    └────────────┘
```

## 本地执行器（Docker）

本地执行器使用 Docker 在本地机器上运行评估容器。

### 前提条件

- Docker 已安装并运行
- `docker` 命令在 PATH 中可用
- GPU 任务需要 GPU 驱动和 nvidia-container-toolkit

### 配置

```yaml
defaults:
  - execution: local
  - deployment: none
  - _self_

execution:
  output_dir: ./results
  mode: sequential  # 或 parallel

  # Docker 特定选项
  docker_args:
    - "--gpus=all"
    - "--shm-size=16g"

  # 容器资源限制
  memory_limit: "64g"
  cpus: 8
```

### 工作原理

1. 启动器读取 `mapping.toml` 查找任务的容器镜像
2. 创建运行配置并挂载卷
3. 通过子进程执行 `docker run`
4. 监控阶段文件（`stage.pre-start`、`stage.running`、`stage.exit`）
5. 从挂载的输出目录收集结果

### 使用示例

```bash
# 简单本地评估
nemo-evaluator-launcher run \
  --config-dir . \
  --config-name local_config

# 带 GPU 分配
nemo-evaluator-launcher run \
  --config-dir . \
  --config-name local_config \
  -o 'execution.docker_args=["--gpus=all"]'
```

### 状态跟踪

状态通过输出目录中的文件标记跟踪：

| 文件 | 含义 |
|------|------|
| `stage.pre-start` | 容器启动中 |
| `stage.running` | 评估进行中 |
| `stage.exit` | 评估完成 |

## Slurm 执行器

Slurm 执行器通过 SSH 将评估作业提交到 HPC 集群。

### 前提条件

- 到集群头节点的 SSH 访问
- Slurm 命令可用（`sbatch`、`squeue`、`sacct`）
- 计算节点可访问 NGC 容器
- 结果的共享文件系统

### 配置

```yaml
defaults:
  - execution: slurm
  - deployment: vllm  # 或 sglang、nim、none
  - _self_

execution:
  # SSH 连接设置
  hostname: cluster.example.com
  username: myuser  # 可选，使用 SSH 配置
  ssh_key_path: ~/.ssh/id_rsa

  # Slurm 作业设置
  account: my_account
  partition: gpu
  qos: normal
  nodes: 1
  gpus_per_node: 8
  cpus_per_task: 32
  memory: "256G"
  walltime: "04:00:00"

  # 输出设置
  output_dir: /shared/nfs/results

  # 容器设置
  container_mounts:
    - "/shared/data:/data:ro"
    - "/shared/models:/models:ro"
```

### 部署选项

在 Slurm 上运行时，可同时部署模型进行评估：

```yaml
# vLLM 部署
deployment:
  type: vllm
  checkpoint_path: /models/llama-3.1-8b
  tensor_parallel_size: 4
  max_model_len: 8192
  gpu_memory_utilization: 0.9

# SGLang 部署
deployment:
  type: sglang
  checkpoint_path: /models/llama-3.1-8b
  tensor_parallel_size: 4

# NVIDIA NIM 部署
deployment:
  type: nim
  nim_model_name: meta/llama-3.1-8b-instruct
```

### 作业提交流程

```
┌─────────────────┐
│ Launcher CLI    │
└────────┬────────┘
         │ SSH
         ▼
┌─────────────────┐
│ Cluster Head    │
│    Node         │
└────────┬────────┘
         │ sbatch
         ▼
┌─────────────────┐
│ Compute Node    │
│                 │
│ ┌─────────────┐ │
│ │ Deployment  │ │
│ │ Container   │ │
│ └─────────────┘ │
│        │        │
│        ▼        │
│ ┌─────────────┐ │
│ │ Evaluation  │ │
│ │ Container   │ │
│ └─────────────┘ │
└─────────────────┘
```

### 状态查询

Slurm 执行器通过 `sacct` 查询作业状态：

```bash
# 状态命令检查这些 Slurm 状态
sacct -j <job_id> --format=JobID,State,ExitCode

# 映射到 ExecutionState：
# PENDING -> pending
# RUNNING -> running
# COMPLETED -> completed
# FAILED -> failed
# CANCELLED -> cancelled
```

### 长时间运行作业

对于 Slurm 上的长时间评估，考虑：

```yaml
execution:
  walltime: "24:00:00"  # 延长 walltime
  # 使用缓存从中断恢复

target:
  api_endpoint:
    adapter_config:
      interceptors:
        - name: caching
          config:
            cache_dir: "/shared/cache"
            reuse_cached_responses: true
```

缓存拦截器通过重用之前的 API 响应帮助恢复中断的评估。

## Lepton 执行器

Lepton 执行器在 Lepton AI 云平台上运行评估。

### 前提条件

- Lepton AI 账户
- 设置 `LEPTON_API_TOKEN` 环境变量
- `leptonai` Python 包（自动安装）

### 配置

```yaml
defaults:
  - execution: lepton
  - deployment: none
  - _self_

execution:
  # Lepton 作业设置
  resource_shape: gpu.a100-80g
  num_replicas: 1

  # 环境
  env_vars:
    NGC_API_KEY: NGC_API_KEY
    HF_TOKEN: HF_TOKEN
```

### 工作原理

1. 启动器创建 Lepton 作业规范
2. 通过 Lepton API 提交作业
3. 可选地为模型服务创建端点
4. 通过 API 轮询作业状态
5. 完成时获取结果

### 端点管理

用于评估 Lepton 托管的模型：

```yaml
target:
  api_endpoint:
    type: lepton
    deployment_name: my-llama-deployment
    # URL 从部署自动生成
```

## 后端选择指南

| 用例 | 推荐后端 |
|------|----------|
| 快速本地测试 | Local |
| 大规模批量评估 | Slurm |
| CI/CD 流水线 | Local 或 Lepton |
| 多模型比较 | Slurm（并行作业）|
| 云原生工作流 | Lepton |
| 自托管模型评估 | Local 或 Slurm |

## 执行数据库

所有后端共享 `ExecutionDB` 跟踪作业：

```
┌─────────────────────────────────────────────┐
│               ExecutionDB (SQLite)           │
│                                              │
│  invocation_id │ job_id │ status │ backend  │
│  ─────────────────────────────────────────  │
│  inv_abc123    │ 12345  │ running │ slurm   │
│  inv_def456    │ cont_1 │ done    │ local   │
└─────────────────────────────────────────────┘
```

通过 CLI 查询：

```bash
# 列出所有调用
nemo-evaluator-launcher ls runs

# 获取特定调用
nemo-evaluator-launcher info <invocation_id>
```

## 故障排除

### 本地执行器

**问题：Docker 权限被拒绝**
```bash
sudo usermod -aG docker $USER
newgrp docker
```

**问题：容器中 GPU 不可用**
```bash
# 安装 nvidia-container-toolkit
sudo apt-get install nvidia-container-toolkit
sudo systemctl restart docker
```

### Slurm 执行器

**问题：SSH 连接失败**
```bash
# 测试 SSH 连接
ssh -v cluster.example.com

# 检查 SSH 密钥权限
chmod 600 ~/.ssh/id_rsa
```

**问题：作业卡在 pending**
```bash
# 检查队列状态
squeue -u $USER

# 检查账户限制
sacctmgr show associations user=$USER
```

### Lepton 执行器

**问题：API token 无效**
```bash
# 验证 token
curl -H "Authorization: Bearer $LEPTON_API_TOKEN" \
  https://api.lepton.ai/v1/jobs
```

**问题：资源规格不可用**
```bash
# 列出可用规格
lepton shape list
```
