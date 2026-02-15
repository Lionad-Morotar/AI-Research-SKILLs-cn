---
name: ray-train
description: 跨集群的分布式训练编排。支持 PyTorch/TensorFlow/HuggingFace 从单机扩展到数千节点。内置 Ray Tune 超参数调优、容错机制、弹性伸缩。适用于在多台机器上训练大规模模型或运行分布式超参数搜索。
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [Ray Train, Distributed Training, Orchestration, Ray, Hyperparameter Tuning, Fault Tolerance, Elastic Scaling, Multi-Node, PyTorch, TensorFlow]
dependencies: ["ray[train]", torch, transformers]
---

# Ray Train - 分布式训练编排

## 快速入门

Ray Train 可以用最少的代码改动，将机器学习训练从单个 GPU 扩展到多节点集群。

**安装**:
```bash
pip install -U "ray[train]"
```

**基础 PyTorch 训练**（单节点）:

```python
import ray
from ray import train
from ray.train import ScalingConfig
from ray.train.torch import TorchTrainer
import torch
import torch.nn as nn

# 定义训练函数
def train_func(config):
    # 你的常规 PyTorch 代码
    model = nn.Linear(10, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    # 为分布式做准备（Ray 处理设备分配）
    model = train.torch.prepare_model(model)

    for epoch in range(10):
        # 你的训练循环
        output = model(torch.randn(32, 10))
        loss = output.sum()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        # 上报指标（自动记录）
        train.report({"loss": loss.item(), "epoch": epoch})

# 运行分布式训练
trainer = TorchTrainer(
    train_func,
    scaling_config=ScalingConfig(
        num_workers=4,  # 4 个 GPU/worker
        use_gpu=True
    )
)

result = trainer.fit()
print(f"Final loss: {result.metrics['loss']}")
```

**就是这样！** Ray 会自动处理：
- 分布式协调
- GPU 分配
- 容错机制
- 检查点
- 指标聚合

## 常用工作流

### 工作流 1：扩展现有 PyTorch 代码

**原始单 GPU 代码**:
```python
model = MyModel().cuda()
optimizer = torch.optim.Adam(model.parameters())

for epoch in range(epochs):
    for batch in dataloader:
        loss = model(batch)
        loss.backward()
        optimizer.step()
```

**Ray Train 版本**（可扩展到多 GPU/多节点）:
```python
from ray.train.torch import TorchTrainer
from ray import train

def train_func(config):
    model = MyModel()
    optimizer = torch.optim.Adam(model.parameters())

    # 为分布式做准备（自动设备分配）
    model = train.torch.prepare_model(model)
    dataloader = train.torch.prepare_data_loader(dataloader)

    for epoch in range(epochs):
        for batch in dataloader:
            loss = model(batch)
            loss.backward()
            optimizer.step()

            # 上报指标
            train.report({"loss": loss.item()})

# 扩展到 8 个 GPU
trainer = TorchTrainer(
    train_func,
    scaling_config=ScalingConfig(num_workers=8, use_gpu=True)
)
trainer.fit()
```

**优势**：相同的代码可在 1 个 GPU 或 1000 个 GPU 上运行

### 工作流 2：HuggingFace Transformers 集成

```python
from ray.train.huggingface import TransformersTrainer
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments

def train_func(config):
    # 加载模型和分词器
    model = AutoModelForCausalLM.from_pretrained("gpt2")
    tokenizer = AutoTokenizer.from_pretrained("gpt2")

    # 训练参数（HuggingFace API）
    training_args = TrainingArguments(
        output_dir="./output",
        num_train_epochs=3,
        per_device_train_batch_size=8,
        learning_rate=2e-5,
    )

    # Ray 自动处理分布式训练
    from transformers import Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
    )

    trainer.train()

# 扩展到多节点（2 节点 × 8 GPU = 16 个 worker）
trainer = TransformersTrainer(
    train_func,
    scaling_config=ScalingConfig(
        num_workers=16,
        use_gpu=True,
        resources_per_worker={"GPU": 1}
    )
)

result = trainer.fit()
```

### 工作流 3：使用 Ray Tune 进行超参数调优

```python
from ray import tune
from ray.train.torch import TorchTrainer
from ray.tune.schedulers import ASHAScheduler

def train_func(config):
    # 使用配置中的超参数
    lr = config["lr"]
    batch_size = config["batch_size"]

    model = MyModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    model = train.torch.prepare_model(model)

    for epoch in range(10):
        # 训练循环
        loss = train_epoch(model, optimizer, batch_size)
        train.report({"loss": loss, "epoch": epoch})

# 定义搜索空间
param_space = {
    "lr": tune.loguniform(1e-5, 1e-2),
    "batch_size": tune.choice([16, 32, 64, 128])
}

# 运行 20 个试验并启用早停
tuner = tune.Tuner(
    TorchTrainer(
        train_func,
        scaling_config=ScalingConfig(num_workers=4, use_gpu=True)
    ),
    param_space=param_space,
    tune_config=tune.TuneConfig(
        num_samples=20,
        scheduler=ASHAScheduler(metric="loss", mode="min")
    )
)

results = tuner.fit()
best = results.get_best_result(metric="loss", mode="min")
print(f"Best hyperparameters: {best.config}")
```

**结果**：跨集群的分布式超参数搜索

### 工作流 4：检查点和容错

```python
from ray import train
from ray.train import Checkpoint

def train_func(config):
    model = MyModel()
    optimizer = torch.optim.Adam(model.parameters())

    # 尝试从检查点恢复
    checkpoint = train.get_checkpoint()
    if checkpoint:
        with checkpoint.as_directory() as checkpoint_dir:
            state = torch.load(f"{checkpoint_dir}/model.pt")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            start_epoch = state["epoch"]
    else:
        start_epoch = 0

    model = train.torch.prepare_model(model)

    for epoch in range(start_epoch, 100):
        loss = train_epoch(model, optimizer)

        # 每 10 个 epoch 保存检查点
        if epoch % 10 == 0:
            checkpoint = Checkpoint.from_directory(
                train.get_context().get_trial_dir()
            )
            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch
            }, checkpoint.path / "model.pt")

            train.report({"loss": loss}, checkpoint=checkpoint)

trainer = TorchTrainer(
    train_func,
    scaling_config=ScalingConfig(num_workers=8, use_gpu=True)
)

# 如果训练失败，自动从检查点恢复
result = trainer.fit()
```

### 工作流 5：多节点训练

```python
from ray.train import ScalingConfig

# 连接到 Ray 集群
ray.init(address="auto")  # 或 ray.init("ray://head-node:10001")

# 跨 4 节点 × 8 GPU = 32 个 worker 训练
trainer = TorchTrainer(
    train_func,
    scaling_config=ScalingConfig(
        num_workers=32,
        use_gpu=True,
        resources_per_worker={"GPU": 1, "CPU": 4},
        placement_strategy="SPREAD"  # 跨节点分布
    )
)

result = trainer.fit()
```

**启动 Ray 集群**:
```bash
# 在头节点上
ray start --head --port=6379

# 在工作节点上
ray start --address=<head-node-ip>:6379
```

## 何时使用及替代方案

**使用 Ray Train 的场景**：
- 跨多台机器训练（多节点）
- 需要大规模超参数调优
- 需要容错机制（自动重启失败的 worker）
- 弹性伸缩（训练期间添加/移除节点）
- 统一框架（PyTorch/TF/HF 使用相同代码）

**主要优势**：
- **多节点编排**：最简单的多节点设置
- **Ray Tune 集成**：业界领先的超参数调优
- **容错机制**：自动从故障中恢复
- **弹性伸缩**：无需重启即可添加/移除节点
- **框架无关**：支持 PyTorch、TensorFlow、HuggingFace、XGBoost

**替代方案**：
- **Accelerate**：单节点多 GPU，更简单
- **PyTorch Lightning**：高级抽象，回调机制
- **DeepSpeed**：最大性能，设置复杂
- **原生 DDP**：最大控制，最小开销

## 常见问题

**问题：Ray 集群无法连接**

检查 ray 状态：
```bash
ray status

# 应该显示：
# - Nodes: 4
# - GPUs: 32
# - Workers: Ready
```

如果未连接：
```bash
# 重启头节点
ray stop
ray start --head --port=6379 --dashboard-host=0.0.0.0

# 重启工作节点
ray stop
ray start --address=<head-ip>:6379
```

**问题：内存不足**

减少 worker 数量或使用梯度累积：
```python
scaling_config=ScalingConfig(
    num_workers=4,  # 从 8 减少
    use_gpu=True
)

# 在 train_func 中，累积梯度
for i, batch in enumerate(dataloader):
    loss = model(batch) / accumulation_steps
    loss.backward()

    if (i + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

**问题：训练速度慢**

检查数据加载是否是瓶颈：
```python
import time

def train_func(config):
    for epoch in range(epochs):
        start = time.time()
        for batch in dataloader:
            data_time = time.time() - start
            # 训练...
            start = time.time()
            print(f"Data loading: {data_time:.3f}s")
```

如果数据加载慢，增加 worker 数量：
```python
dataloader = DataLoader(dataset, num_workers=8)
```

## 高级主题

**多节点设置**：参见 [references/multi-node.md](references/multi-node.md) 了解在 AWS、GCP、Kubernetes 和 SLURM 上部署 Ray 集群。

**超参数调优**：参见 [references/hyperparameter-tuning.md](references/hyperparameter-tuning.md) 了解 Ray Tune 集成、搜索算法（Optuna、HyperOpt）和基于种群的训练。

**自定义训练循环**：参见 [references/custom-loops.md](references/custom-loops.md) 了解高级 Ray Train 用法、自定义后端以及与其他框架的集成。

## 硬件要求

- **单节点**：1+ GPU（或 CPU）
- **多节点**：2+ 台具有网络连接的机器
- **云平台**：AWS、GCP、Azure（Ray 自动伸缩）
- **本地部署**：Kubernetes、SLURM 集群

**支持的加速器**：
- NVIDIA GPU（CUDA）
- AMD GPU（ROCm）
- TPU（Google Cloud）
- CPU

## 资源

- 文档：https://docs.ray.io/en/latest/train/train.html
- GitHub：https://github.com/ray-project/ray ⭐ 36,000+
- 版本：2.40.0+
- 示例：https://docs.ray.io/en/latest/train/examples.html
- Slack：https://forms.gle/9TSdDYUgxYs8SA9e8
- 使用者：OpenAI、Uber、Spotify、Shopify、Instacart

