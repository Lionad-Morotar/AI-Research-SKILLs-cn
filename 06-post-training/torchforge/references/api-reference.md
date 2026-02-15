# torchforge API 参考

## 架构概述

torchforge 实现了一个完全异步的强化学习系统，基于：

- **Monarch**：PyTorch 原生分布式协调框架
- **TorchTitan**：Meta 的生产级大语言模型训练平台
- **vLLM**：高吞吐量推理引擎

```
┌─────────────────────────────────────────────────────────┐
│ Application Layer (Your Code)                           │
│ - Define reward models, loss functions, sampling        │
└─────────────────────┬───────────────────────────────────┘
                      │
┌─────────────────────▼───────────────────────────────────┐
│ Forge API Layer                                         │
│ - ForgeActor, Service                                   │
│ - Async service interfaces                              │
└─────────────────────┬───────────────────────────────────┘
                      │
┌─────────────────────▼───────────────────────────────────┐
│ Distributed Services (Monarch)                          │
│ ├── TitanTrainer (TorchTitan FSDP)                     │
│ ├── Generator (vLLM inference)                          │
│ └── ReferenceModel (frozen KL baseline)                │
└─────────────────────────────────────────────────────────┘
```

## 核心类

### ForgeActor

Forge actor 的基类，具有可配置的资源属性。

**位置**：`forge.controller.actor.ForgeActor`

```python
from forge.controller.actor import ForgeActor

class MyActor(ForgeActor):
    procs = 1           # Number of processes
    hosts = None        # Host distribution
    with_gpus = True    # GPU allocation flag
    num_replicas = 1    # Service replica count
    mesh_name = None    # Process mesh identifier
```

**类方法**：
- `as_actor(*args, **actor_kwargs)` → 使用 .options() 配置生成单个 actor
- `launch(*args, **kwargs)` → 配置并部署新的 actor 副本
- `options(*, procs=1, hosts=None, with_gpus=False, num_replicas=1, mesh_name=None, **kwargs)` → 预配置 actor 类
- `shutdown(actor)` → 终止 actor 实例

### TitanTrainer

基于 TorchTitan 训练引擎构建的通用训练器 actor。

**位置**：`forge.actors.trainer.TitanTrainer`

**关键方法**：
- `forward_backward(batch)` → 前向和反向传播
- `train_step()` → 完整的训练步骤
- `setup()` / `cleanup()` → 生命周期方法
- `clear_gradients()` → 重置梯度
- `save()` / `load()` → 检查点操作
- `push_weights()` → 将权重同步到推理服务
- `get_config()` / `get_status()` → 内省方法

**属性**：`job`、`model`、`optimizer`、`lr_scheduler`、`training`、`parallelism`、`checkpoint`、`activation_checkpoint`、`compile`、`quantize`、`comm`、`memory_estimation`、`state_dict_key`

### Generator

基于 vLLM 的生成器，用于推理。

**位置**：`forge.actors.generator.Generator`

```python
from forge.actors.generator import Generator

generator = Generator(
    engine_args=<factory>,
    sampling_params=<factory>,
    prefetch_weights_to_shm=True,
    n_fetcher_procs=8
)
```

**关键方法**：
- `generate()` → 生成补全结果
- `run()` → 异步生成循环
- `update_weights()` → 从训练器接收新权重
- `get_version()` / `get_vllm_config()` → 内省方法

**返回值**：`Completion` 数据类，包含字段：`prompt`、`text`、`token_ids`、`logprobs`

### ReferenceModel

用于计算 KL 散度的冻结策略副本。

**位置**：`forge.actors.reference_model.ReferenceModel`

维护策略的冻结副本，用于在不进行梯度计算的情况下计算优势值。

**关键方法**：
- `forward()` → 无梯度推理
- `setup()` → 从检查点初始化

### Service

用于管理副本的无 actor 服务实现。

**位置**：`forge.controller.service.service.Service`

```python
Service(cfg, actor_def, actor_args, actor_kwargs)
```

**方法**：
- `call_all(function, *args, **kwargs)` → 在所有健康副本上调用函数
- `get_metrics()` → 返回 ServiceMetrics 对象
- `start_session()` / `terminate_session(sess_id)` → 会话管理
- `stop()` → 停止服务及所有副本

## 配置（TorchTitan）

torchforge 使用 TorchTitan 的配置系统：

### 作业配置

```python
from torchtitan.config.job_config import Job

@dataclass
class Job:
    config_file: str
    dump_folder: str
    description: str
    print_config: bool
    custom_config_module: str
```

### 模型配置

```python
from torchtitan.config.job_config import Model

@dataclass
class Model:
    name: str
    flavor: str
    hf_assets_path: str
    tokenizer_path: str
    converters: list
    print_after_conversion: bool
```

### 训练配置

```python
from torchtitan.config.job_config import Training

@dataclass
class Training:
    dataset: str
    dataset_path: str
    local_batch_size: int
    global_batch_size: int
    seq_len: int
    max_norm: float
    steps: int
    dtype: str
    mixed_precision_param: str
    mixed_precision_reduce: str
    gc_freq: int
    seed: int
    deterministic: bool
    enable_cpu_offload: bool
    # ... additional fields
```

### 并行配置

```python
from torchtitan.config.job_config import Parallelism

@dataclass
class Parallelism:
    # Parallelism degrees
    data_parallel_shard_degree: int
    data_parallel_replicate_degree: int
    tensor_parallel_degree: int
    pipeline_parallel_degree: int
    context_parallel_degree: int
    expert_parallel_degree: int
    # FSDP configuration options
    # ... additional fields
```

### 优化器配置

```python
from torchtitan.config.job_config import Optimizer

@dataclass
class Optimizer:
    name: str
    lr: float
    beta1: float
    beta2: float
    eps: float
    weight_decay: float
    implementation: str
    early_step_in_backward: bool
```

## YAML 配置示例

```yaml
# config/grpo_math.yaml
model: "Qwen/Qwen2.5-7B-Instruct"

dataset:
  path: "openai/gsm8k"
  split: "train"
  streaming: true

training:
  batch_size: 4
  learning_rate: 1e-6
  seq_len: 4096
  dtype: bfloat16
  gradient_accumulation_steps: 4

grpo:
  n_samples: 8
  clip_low: 0.2
  clip_high: 0.28
  beta: 0.1
  temperature: 0.7

services:
  generator:
    procs: 1
    num_replicas: 1
    with_gpus: true
  trainer:
    procs: 1
    num_replicas: 1
    with_gpus: true
  ref_model:
    procs: 1
    num_replicas: 1
    with_gpus: true
```

## 启动命令

### SFT 训练（2+ GPU）

```bash
python -m apps.sft.main --config apps/sft/llama3_8b.yaml
```

### GRPO 训练（3+ GPU）

```bash
python -m apps.grpo.main --config apps/grpo/qwen3_1_7b.yaml
```

### 多 GPU 分布式

```bash
python -m apps.grpo.main \
    --config config/distributed.yaml \
    --trainer.procs 4 \
    --generator.procs 4
```

## 异步通信模式

torchforge 使用 async/await 模式进行服务通信：

```python
# Route: async point-to-point
response = await service.method.route(arg1, arg2)

# Fanout: broadcast to all replicas
await service.update_weights.fanout(training_step)
```

## 安装

```bash
# Create environment
conda create -n forge python=3.12
conda activate forge

# Install (handles PyTorch nightly + dependencies)
./scripts/install.sh

# ROCm (AMD GPUs)
./scripts/install_rocm.sh

# Verify
python -c "import torch, forge, vllm; print('OK')"
```

**要求**：
- PyTorch >= 2.9.0 (nightly)
- Monarch
- TorchTitan
- vLLM

## 实验性警告

Monarch 和 torchforge 均为实验性项目。随着项目从早期采用者处学习经验，API 可能会发生变化。

## 资源

- 文档：https://meta-pytorch.org/torchforge
- GitHub：https://github.com/meta-pytorch/torchforge
- Discord：https://discord.gg/YsTYBh6PD9
- TorchTitan：https://github.com/pytorch/torchtitan
- Monarch：https://github.com/meta-pytorch/monarch
- 博客：https://pytorch.org/blog/introducing-torchforge/
