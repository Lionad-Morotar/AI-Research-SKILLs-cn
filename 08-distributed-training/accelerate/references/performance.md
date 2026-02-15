# Accelerate 性能调优

## 性能分析

### 基础性能分析

```python
from accelerate import Accelerator
import time

accelerator = Accelerator()

# 预热
for _ in range(10):
    batch = next(iter(dataloader))
    outputs = model(**batch)
    loss = outputs.loss
    accelerator.backward(loss)
    optimizer.step()
    optimizer.zero_grad()

# 分析训练循环
start = time.time()
total_batches = 100

for i, batch in enumerate(dataloader):
    if i >= total_batches:
        break

    outputs = model(**batch)
    loss = outputs.loss
    accelerator.backward(loss)
    optimizer.step()
    optimizer.zero_grad()

accelerator.wait_for_everyone()  # 同步所有进程
elapsed = time.time() - start

# 指标
batches_per_sec = total_batches / elapsed
samples_per_sec = (total_batches * batch_size * accelerator.num_processes) / elapsed

print(f"吞吐量: {samples_per_sec:.2f} 样本/秒")
print(f"批次/秒: {batches_per_sec:.2f}")
```

### PyTorch Profiler 集成

```python
from torch.profiler import profile, ProfilerActivity

with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    record_shapes=True,
    profile_memory=True,
    with_stack=True
) as prof:
    for i, batch in enumerate(dataloader):
        if i >= 10:  # 分析前 10 个批次
            break

        outputs = model(**batch)
        loss = outputs.loss
        accelerator.backward(loss)
        optimizer.step()
        optimizer.zero_grad()

# 打印分析结果
print(prof.key_averages().table(
    sort_by="cuda_time_total", row_limit=20
))

# 导出到 Chrome tracing
prof.export_chrome_trace("trace.json")
# 在 chrome://tracing 查看
```

## 内存优化

### 1. 梯度累积

**问题**：大批次大小导致 OOM

**解决方案**：跨微批次累积梯度

```python
accelerator = Accelerator(gradient_accumulation_steps=8)

# 有效批次 = batch_size × accumulation_steps × num_gpus
# 示例：4 × 8 × 8 = 256

for batch in dataloader:
    with accelerator.accumulate(model):  # 处理累积逻辑
        outputs = model(**batch)
        loss = outputs.loss
        accelerator.backward(loss)
        optimizer.step()
        optimizer.zero_grad()
```

**内存节省**：8 倍激活内存减少（8 个累积步）

### 2. 梯度检查点

**在模型中启用**：

```python
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "gpt2",
    use_cache=False  # 梯度检查点所需
)

# 启用检查点
model.gradient_checkpointing_enable()

# 用 Accelerate 准备
model = accelerator.prepare(model)
```

**内存节省**：30-50%，速度下降 10-15%

### 3. 混合精度

**BF16（A100/H100）**：
```python
accelerator = Accelerator(mixed_precision='bf16')

# 自动混合精度
for batch in dataloader:
    outputs = model(**batch)  # 前向在 BF16
    loss = outputs.loss
    accelerator.backward(loss)  # 反向在 FP32
    optimizer.step()
```

**FP16（V100，较老 GPU）**：
```python
from accelerate.utils import GradScalerKwargs

scaler_kwargs = GradScalerKwargs(
    init_scale=2.**16,
    growth_interval=2000
)

accelerator = Accelerator(
    mixed_precision='fp16',
    kwargs_handlers=[scaler_kwargs]
)
```

**内存节省**：相比 FP32 节省 50%

### 4. CPU 卸载（DeepSpeed）

```python
from accelerate.utils import DeepSpeedPlugin

ds_plugin = DeepSpeedPlugin(
    zero_stage=3,
    offload_optimizer_device="cpu",  # 卸载优化器到 CPU
    offload_param_device="cpu",      # 卸载参数到 CPU
)

accelerator = Accelerator(
    deepspeed_plugin=ds_plugin,
    mixed_precision='bf16'
)
```

**内存节省**：优化器状态 10-20 倍，参数 5-10 倍

**权衡**：由于 CPU-GPU 传输，速度下降 20-30%

### 5. Flash Attention

```python
# 安装 flash-attn
# pip install flash-attn

from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "gpt2",
    attn_implementation="flash_attention_2"  # 启用 Flash Attention 2
)

model = accelerator.prepare(model)
```

**内存节省**：注意力 50%，速度提升 2 倍

**要求**：A100/H100，序列长度必须是 128 的倍数

## 通信优化

### 1. 梯度分桶（DDP）

```python
from accelerate.utils import DistributedDataParallelKwargs

ddp_kwargs = DistributedDataParallelKwargs(
    bucket_cap_mb=25,  # 梯度归约的分桶大小
    gradient_as_bucket_view=True,  # 减少内存复制
    static_graph=False  # 如果模型不变则设为 True
)

accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])
```

**推荐分桶大小**：
- 小模型（<1B）：25 MB
- 中等模型（1-10B）：50-100 MB
- 大模型（>10B）：100-200 MB

### 2. 查找未使用参数

```python
# 仅当模型有未使用参数时启用（较慢！）
ddp_kwargs = DistributedDataParallelKwargs(
    find_unused_parameters=True
)
```

**使用场景**：有条件分支的模型（如混合专家）

**代价**：速度下降 10-20%

### 3. NCCL 调优

```bash
# 启动前设置环境变量
export NCCL_DEBUG=INFO           # 调试信息
export NCCL_IB_DISABLE=0         # 启用 InfiniBand
export NCCL_SOCKET_IFNAME=eth0   # 网络接口
export NCCL_P2P_LEVEL=NVL        # 使用 NVLink

accelerate launch train.py
```

**NCCL_P2P_LEVEL 选项**：
- `NVL`：NVLink（最快，节点内）
- `PIX`：PCIe（快，节点内）
- `PHB`：PCIe 主机桥（慢，跨节点）

## 数据加载优化

### 1. DataLoader 工作进程

```python
from torch.utils.data import DataLoader

train_loader = DataLoader(
    dataset,
    batch_size=32,
    num_workers=4,      # 并行数据加载
    pin_memory=True,    # 固定内存以加快 GPU 传输
    prefetch_factor=2,  # 每个工作进程预取的批次
    persistent_workers=True  # 在 epoch 间保持工作进程存活
)

train_loader = accelerator.prepare(train_loader)
```

**建议**：
- `num_workers`：每 GPU 2-4 个（8 GPU → 16-32 个工作进程）
- `pin_memory`：GPU 训练始终为 True
- `prefetch_factor`：2-4（数据加载慢时更高）

### 2. 数据预处理

```python
from datasets import load_dataset

# 不好的方式：训练期间预处理（慢）
dataset = load_dataset("openwebtext")

for batch in dataset:
    tokens = tokenizer(batch['text'])  # 慢！
    ...

# 好的方式：预处理一次，保存
dataset = load_dataset("openwebtext")
tokenized = dataset.map(
    lambda x: tokenizer(x['text']),
    batched=True,
    num_proc=8,  # 并行预处理
    remove_columns=['text']
)
tokenized.save_to_disk("preprocessed_data")

# 加载预处理后的数据
dataset = load_from_disk("preprocessed_data")
```

### 3. 更快的分词

```python
import os

# 启用基于 Rust 的分词器（10 倍更快）
os.environ["TOKENIZERS_PARALLELISM"] = "true"

from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "gpt2",
    use_fast=True  # 使用快速 Rust 分词器
)
```

## 编译（PyTorch 2.0+）

### 编译模型

```python
import torch

# 编译模型以加快执行
model = torch.compile(
    model,
    mode="reduce-overhead",  # 选项：default、reduce-overhead、max-autotune
    fullgraph=False,         # 编译整个图（更严格）
    dynamic=True             # 支持动态形状
)

model = accelerator.prepare(model)
```

**加速**：根据模型提升 10-50%

**编译模式**：
- `default`：平衡（大多数情况最佳）
- `reduce-overhead`：最小开销（小批次最佳）
- `max-autotune`：最大性能（编译慢，生产环境最佳）

### 编译最佳实践

```python
# 不好的方式：prepare 后编译（无法工作）
model = accelerator.prepare(model)
model = torch.compile(model)  # 错误！

# 好的方式：prepare 前编译
model = torch.compile(model)
model = accelerator.prepare(model)

# 训练循环
for batch in dataloader:
    # 第一次迭代：慢（编译）
    # 后续迭代：快（已编译）
    outputs = model(**batch)
    ...
```

## 不同策略基准测试

### 脚本模板

```python
import time
import torch
from accelerate import Accelerator

def benchmark_strategy(strategy_name, accelerator_kwargs):
    """基准测试特定训练策略。"""
    accelerator = Accelerator(**accelerator_kwargs)

    # 设置
    model = create_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    dataloader = create_dataloader()

    model, optimizer, dataloader = accelerator.prepare(
        model, optimizer, dataloader
    )

    # 预热
    for i, batch in enumerate(dataloader):
        if i >= 10:
            break
        outputs = model(**batch)
        loss = outputs.loss
        accelerator.backward(loss)
        optimizer.step()
        optimizer.zero_grad()

    # 基准测试
    accelerator.wait_for_everyone()
    torch.cuda.synchronize()
    start = time.time()

    num_batches = 100
    for i, batch in enumerate(dataloader):
        if i >= num_batches:
            break

        outputs = model(**batch)
        loss = outputs.loss
        accelerator.backward(loss)
        optimizer.step()
        optimizer.zero_grad()

    accelerator.wait_for_everyone()
    torch.cuda.synchronize()
    elapsed = time.time() - start

    # 指标
    throughput = (num_batches * batch_size * accelerator.num_processes) / elapsed
    memory_used = torch.cuda.max_memory_allocated() / 1e9  # GB

    if accelerator.is_main_process:
        print(f"\n{strategy_name}:")
        print(f"  吞吐量: {throughput:.2f} 样本/秒")
        print(f"  内存: {memory_used:.2f} GB")
        print(f"  时间: {elapsed:.2f} 秒")

    torch.cuda.reset_peak_memory_stats()

# 基准测试不同策略
strategies = [
    ("DDP + FP32", {}),
    ("DDP + BF16", {"mixed_precision": "bf16"}),
    ("DDP + BF16 + 梯度累积", {"mixed_precision": "bf16", "gradient_accumulation_steps": 4}),
    ("FSDP", {"fsdp_plugin": fsdp_plugin}),
    ("DeepSpeed ZeRO-2", {"deepspeed_plugin": ds_plugin_stage2}),
    ("DeepSpeed ZeRO-3", {"deepspeed_plugin": ds_plugin_stage3}),
]

for name, kwargs in strategies:
    benchmark_strategy(name, kwargs)
```

## 性能检查清单

**训练前**：
- [ ] 使用 BF16/FP16 混合精度
- [ ] 启用梯度检查点（如果 OOM）
- [ ] 设置适当的 `num_workers`（每 GPU 2-4 个）
- [ ] 启用 `pin_memory=True`
- [ ] 预处理数据一次，不要在训练期间处理
- [ ] 用 `torch.compile` 编译模型（PyTorch 2.0+）

**大模型**：
- [ ] 使用 FSDP 或 DeepSpeed ZeRO-3
- [ ] 启用 CPU 卸载（如果仍然 OOM）
- [ ] 使用 Flash Attention
- [ ] 增加梯度累积

**多节点**：
- [ ] 检查网络拓扑（InfiniBand > 以太网）
- [ ] 调优 NCCL 设置
- [ ] 对 DDP 使用更大的分桶大小
- [ ] 验证张量并行的 NVLink

**性能分析**：
- [ ] 分析前 10-100 个批次
- [ ] 检查 GPU 利用率（`nvidia-smi dmon`）
- [ ] 检查数据加载时间（应 <5% 迭代时间）
- [ ] 识别通信瓶颈

## 常见性能问题

### 问题：GPU 利用率低（<80%）

**原因 1**：数据加载瓶颈
```python
# 解决方案：增加工作进程和预取
num_workers=8
prefetch_factor=4
```

**原因 2**：批次大小太小
```python
# 解决方案：增加批次大小或使用梯度累积
batch_size=32  # 增加
gradient_accumulation_steps=4  # 或累积
```

### 问题：内存使用高

**解决方案 1**：梯度检查点
```python
model.gradient_checkpointing_enable()
```

**解决方案 2**：减少批次大小，增加累积
```python
batch_size=8  # 从 32 减少
gradient_accumulation_steps=16  # 保持有效批次
```

**解决方案 3**：使用 FSDP 或 DeepSpeed ZeRO-3
```python
accelerator = Accelerator(fsdp_plugin=fsdp_plugin)
```

### 问题：多 GPU 训练慢

**原因**：通信瓶颈

**检查 1**：梯度分桶大小
```python
ddp_kwargs = DistributedDataParallelKwargs(bucket_cap_mb=100)
```

**检查 2**：NCCL 设置
```bash
export NCCL_DEBUG=INFO
# 检查 "Using NVLS"（好）vs "Using PHB"（坏）
```

**检查 3**：网络带宽
```bash
# 测试 GPU 间带宽
nvidia-smi nvlink -s
```

## 资源

- Accelerate 性能：https://huggingface.co/docs/accelerate/usage_guides/performance
- PyTorch Profiler：https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html
- NCCL 调优：https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html
- Flash Attention：https://github.com/Dao-AILab/flash-attention
