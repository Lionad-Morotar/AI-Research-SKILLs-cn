# PyTorch Lightning 分布式训练

## 分布式策略

Lightning 支持多种分布式策略，只需更改一个参数即可。

### 1. DDP (DistributedDataParallel)

**多 GPU 的默认策略**：

```python
# 在所有可用 GPU 上自动 DDP
trainer = L.Trainer(accelerator='gpu', devices=4, strategy='ddp')

# 或自动检测
trainer = L.Trainer(accelerator='gpu', devices='auto')
```

**DDP 工作原理**：
- 在每个 GPU 上复制模型
- 每个 GPU 处理不同的批次
- 梯度在 GPU 间进行全归约
- 模型权重同步

**启动**：
```bash
# Lightning 自动处理进程生成
python train.py
```

**DDP 配置**：
```python
from lightning.pytorch.strategies import DDPStrategy

strategy = DDPStrategy(
    find_unused_parameters=False,  # 如果模型有未使用参数则设为 True
    gradient_as_bucket_view=True,  # 内存优化
    static_graph=False,  # 如果图不变则设为 True
)

trainer = L.Trainer(strategy=strategy)
```

### 2. FSDP (完全分片数据并行)

**适用于大模型（7B+ 参数）**：

```python
from lightning.pytorch.strategies import FSDPStrategy

strategy = FSDPStrategy(
    sharding_strategy="FULL_SHARD",  # 相当于 ZeRO-3
    activation_checkpointing=None,   # 或指定层类型
    cpu_offload=False,               # CPU 卸载以节省内存
)

trainer = L.Trainer(
    accelerator='gpu',
    devices=8,
    strategy=strategy,
    precision='bf16'  # FSDP 推荐使用
)

trainer.fit(model, train_loader)
```

**FSDP 分片策略**：
```python
# FULL_SHARD（内存效率最高，相当于 ZeRO-3）
strategy = FSDPStrategy(sharding_strategy="FULL_SHARD")

# SHARD_GRAD_OP（内存效率较低，相当于 ZeRO-2）
strategy = FSDPStrategy(sharding_strategy="SHARD_GRAD_OP")

# NO_SHARD（不分片，类似 DDP）
strategy = FSDPStrategy(sharding_strategy="NO_SHARD")
```

**自动包装策略**（包装 transformer 块）：
```python
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from transformers.models.gpt2.modeling_gpt2 import GPT2Block
import functools

auto_wrap_policy = functools.partial(
    transformer_auto_wrap_policy,
    transformer_layer_cls={GPT2Block}
)

strategy = FSDPStrategy(
    auto_wrap_policy=auto_wrap_policy,
    activation_checkpointing_policy={GPT2Block}  # 对这些块进行检查点
)
```

### 3. DeepSpeed

**适用于超大模型（70B+ 参数）**：

```python
from lightning.pytorch.strategies import DeepSpeedStrategy

# DeepSpeed ZeRO-3 带 CPU 卸载
strategy = DeepSpeedStrategy(
    stage=3,                       # ZeRO-3
    offload_optimizer=True,        # CPU 卸载优化器
    offload_parameters=True,       # CPU 卸载参数
    cpu_checkpointing=True,        # 检查点到 CPU
)

trainer = L.Trainer(
    accelerator='gpu',
    devices=8,
    strategy=strategy,
    precision='bf16'
)

trainer.fit(model, train_loader)
```

**DeepSpeed 配置文件**：
```json
{
  "train_batch_size": "auto",
  "train_micro_batch_size_per_gpu": "auto",
  "gradient_accumulation_steps": "auto",
  "zero_optimization": {
    "stage": 3,
    "offload_optimizer": {
      "device": "cpu",
      "pin_memory": true
    },
    "offload_param": {
      "device": "cpu",
      "pin_memory": true
    },
    "overlap_comm": true,
    "contiguous_gradients": true,
    "reduce_bucket_size": 5e8,
    "stage3_prefetch_bucket_size": 5e8,
    "stage3_param_persistence_threshold": 1e6
  },
  "bf16": {
    "enabled": true
  }
}
```

**使用配置文件**：
```python
strategy = DeepSpeedStrategy(config='deepspeed_config.json')
trainer = L.Trainer(strategy=strategy)
```

### 4. DDP Spawn

**Windows 兼容的 DDP**：

```python
# 当 DDP 不工作时使用（如 Windows、Jupyter）
trainer = L.Trainer(
    accelerator='gpu',
    devices=2,
    strategy='ddp_spawn'  # 生成新进程
)
```

**注意**：由于进程生成开销，比 DDP 慢

## 多节点训练

### 设置多节点集群

**节点 0（主节点）**：
```bash
export MASTER_ADDR=192.168.1.100
export MASTER_PORT=12355
export WORLD_SIZE=16  # 2 节点 × 8 GPU
export NODE_RANK=0

python train.py
```

**节点 1（工作节点）**：
```bash
export MASTER_ADDR=192.168.1.100
export MASTER_PORT=12355
export WORLD_SIZE=16
export NODE_RANK=1

python train.py
```

**训练脚本**：
```python
trainer = L.Trainer(
    accelerator='gpu',
    devices=8,              # 每节点 GPU 数
    num_nodes=2,            # 总节点数
    strategy='ddp'
)

trainer.fit(model, train_loader)
```

### SLURM 集成

**SLURM 作业脚本**：
```bash
#!/bin/bash
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:8
#SBATCH --time=24:00:00

# Lightning 自动检测 SLURM 环境
srun python train.py
```

**训练脚本**（无需修改）：
```python
# Lightning 自动读取 SLURM 环境变量
trainer = L.Trainer(
    accelerator='gpu',
    devices=8,
    num_nodes=4,  # 来自 SBATCH --nodes
    strategy='ddp'
)
```

### Kubernetes (KubeFlow)

**训练脚本**：
```python
import os

# Lightning 自动检测 Kubernetes
trainer = L.Trainer(
    accelerator='gpu',
    devices=int(os.getenv('WORLD_SIZE', 1)),
    strategy='ddp'
)
```

## 混合精度训练

### BF16 (A100/H100)

```python
trainer = L.Trainer(
    precision='bf16',  # 或 'bf16-mixed'
    accelerator='gpu'
)
```

**优势**：
- 不需要梯度缩放器
- 与 FP32 相同的动态范围
- 2 倍加速，50% 内存减少

### FP16 (V100，较旧 GPU)

```python
trainer = L.Trainer(
    precision='16-mixed',  # 或直接 '16'
    accelerator='gpu'
)
```

**自动梯度缩放**由 Lightning 处理

### FP8 (H100)

```python
# 需要 transformer_engine
# pip install transformer-engine[pytorch]

trainer = L.Trainer(
    precision='transformer-engine',
    accelerator='gpu'
)
```

**优势**：在 H100 上比 BF16 快 2 倍

## 梯度累积

**模拟更大的批次大小**：

```python
trainer = L.Trainer(
    accumulate_grad_batches=4,  # 累积 4 个批次
    precision='bf16'
)

# 有效批次 = batch_size × accumulate_grad_batches × num_gpus
# 示例：32 × 4 × 8 = 1024
```

**动态累积**：
```python
# 训练早期累积更多
trainer = L.Trainer(
    accumulate_grad_batches={
        0: 8,   # Epoch 0-4：累积 8
        5: 4,   # Epoch 5-9：累积 4
        10: 2   # Epoch 10+：累积 2
    }
)
```

## 分布式检查点

### 保存检查点

```python
from lightning.pytorch.callbacks import ModelCheckpoint

# 默认只有 rank 0 保存
checkpoint = ModelCheckpoint(
    dirpath='checkpoints/',
    filename='model-{epoch:02d}',
    save_top_k=3
)

trainer = L.Trainer(callbacks=[checkpoint], strategy='ddp')
trainer.fit(model, train_loader)
```

**手动保存**：
```python
class MyModel(L.LightningModule):
    def training_step(self, batch, batch_idx):
        # 训练...
        loss = ...

        # 每 1000 步保存一次（仅 rank 0）
        if batch_idx % 1000 == 0 and self.trainer.is_global_zero:
            self.trainer.save_checkpoint(f'checkpoint_step_{batch_idx}.ckpt')

        return loss
```

### 加载检查点

```python
# 恢复训练
trainer = L.Trainer(strategy='ddp')
trainer.fit(model, train_loader, ckpt_path='checkpoints/last.ckpt')

# 加载用于推理
model = MyModel.load_from_checkpoint('checkpoints/best.ckpt')
model.eval()
```

## 策略比较

| 策略 | 内存效率 | 速度 | 使用场景 |
|------|---------|------|----------|
| DDP | 低 | 快 | 小模型（<7B），单节点 |
| FSDP | 高 | 中 | 大模型（7-70B） |
| DeepSpeed ZeRO-2 | 中 | 快 | 中等模型（1-13B） |
| DeepSpeed ZeRO-3 | 很高 | 较慢 | 超大模型（70B+） |
| DDP Spawn | 低 | 慢 | Windows，调试 |

## 最佳实践

### 1. 选择正确的策略

```python
# 模型大小指南
if model_params < 1e9:  # <1B
    strategy = 'ddp'
elif model_params < 7e9:  # 1-7B
    strategy = 'ddp' or DeepSpeedStrategy(stage=2)
elif model_params < 70e9:  # 7-70B
    strategy = FSDPStrategy(sharding_strategy="FULL_SHARD")
else:  # 70B+
    strategy = DeepSpeedStrategy(stage=3, offload_optimizer=True)

trainer = L.Trainer(strategy=strategy)
```

### 2. 避免同步问题

```python
class MyModel(L.LightningModule):
    def training_step(self, batch, batch_idx):
        # 错误：这在所有 GPU 上独立运行
        if batch_idx % 100 == 0:
            self.log_something()  # 在 8 个 GPU 上记录 8 次！

        # 正确：使用 is_global_zero
        if batch_idx % 100 == 0 and self.trainer.is_global_zero:
            self.log_something()  # 只记录一次

        loss = ...
        return loss
```

### 3. 高效数据加载

```python
from torch.utils.data import DataLoader, DistributedSampler

# Lightning 自动处理 DistributedSampler
train_loader = DataLoader(
    dataset,
    batch_size=32,
    num_workers=4,  # 每 GPU 4 个工作进程
    pin_memory=True,
    persistent_workers=True
)

# Lightning 在 DDP 中自动用 DistributedSampler 包装
trainer.fit(model, train_loader)
```

### 4. 减少通信开销

```python
from lightning.pytorch.strategies import DDPStrategy

strategy = DDPStrategy(
    gradient_as_bucket_view=True,  # 减少内存拷贝
    static_graph=True,  # 如果模型图不变（更快）
)

trainer = L.Trainer(strategy=strategy)
```

## 常见问题

### 问题：NCCL 超时

**症状**：训练挂起，出现 `NCCL timeout` 错误

**解决方案 1**：增加超时时间
```bash
export NCCL_TIMEOUT=3600  # 1 小时
python train.py
```

**解决方案 2**：检查网络
```bash
# 测试节点间通信
nvidia-smi nvlink -s

# 验证所有节点可以互相 ping 通
ping <node-2-ip>
```

### 问题：FSDP 内存不足

**解决方案**：启用 CPU 卸载
```python
strategy = FSDPStrategy(
    sharding_strategy="FULL_SHARD",
    cpu_offload=True  # 卸载到 CPU
)
```

### 问题：DDP 结果不一致

**原因**：每个 GPU 使用不同的随机种子

**解决方案**：在 LightningModule 中设置种子
```python
class MyModel(L.LightningModule):
    def __init__(self):
        super().__init__()
        L.seed_everything(42, workers=True)  # 所有地方使用相同种子
```

### 问题：DeepSpeed 配置错误

**解决方案**：使用 Lightning 的自动配置
```python
strategy = DeepSpeedStrategy(
    stage=3,
    # 不指定配置文件，Lightning 自动生成
)
```

## 资源

- 分布式策略：https://lightning.ai/docs/pytorch/stable/accelerators/gpu_intermediate.html
- FSDP 指南：https://lightning.ai/docs/pytorch/stable/advanced/model_parallel/fsdp.html
- DeepSpeed：https://lightning.ai/docs/pytorch/stable/advanced/model_parallel/deepspeed.html
- 多节点：https://lightning.ai/docs/pytorch/stable/clouds/cluster.html
