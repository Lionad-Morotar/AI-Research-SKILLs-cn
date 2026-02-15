# 分布式训练

LitGPT 中 FSDP（完全分片数据并行）分布式训练指南，用于扩展到多 GPU 和多节点。

## 概述

LitGPT 使用 **Lightning Fabric** 和 **FSDP** 在多个 GPU 之间分布式训练。FSDP 分片模型参数、梯度和优化器状态，从而能够训练超过单 GPU 内存容量的模型。

**何时使用 FSDP**：
- 模型无法放入单个 GPU
- 希望通过多 GPU 加速训练
- 训练参数量 >7B 的模型
- 需要跨多个节点扩展

## 快速开始

### 单节点多 GPU

```bash
# 在 4 个 GPU 上训练 Llama 2 7B
litgpt finetune_lora meta-llama/Llama-2-7b-hf \
  --devices 4 \
  --data JSON \
  --data.json_path data/alpaca.json
```

当 `devices > 1` 时，FSDP **自动启用**。

### 多节点训练

```bash
# 在 2 个节点上训练，每节点 8 个 GPU（共 16 个）
litgpt finetune_lora meta-llama/Llama-2-70b-hf \
  --devices 8 \
  --num_nodes 2 \
  --data JSON \
  --data.json_path data/alpaca.json
```

## FSDP 配置

### 默认 FSDP 策略

当使用多个设备时，LitGPT 应用以下 FSDP 配置：

```python
from lightning.fabric.strategies import FSDPStrategy
from litgpt.model import Block

strategy = FSDPStrategy(
    auto_wrap_policy={Block},
    state_dict_type="full",
    sharding_strategy="HYBRID_SHARD"
)
```

**参数说明**：
- `auto_wrap_policy={Block}`：自动用 FSDP 包装每个 transformer `Block`
- `state_dict_type="full"`：保存完整模型（在 rank 0 上组装），便于部署
- `sharding_strategy="HYBRID_SHARD"`：分片参数、梯度和优化器状态

### 分片策略

| 策略 | 分片内容 | 通信 | 使用场景 |
|----------|--------|---------------|----------|
| `FULL_SHARD` (ZeRO-3) | 参数 + 梯度 + 优化器 | 前向/反向前 all-gather | 最大内存节省 |
| `SHARD_GRAD_OP` (ZeRO-2) | 仅梯度和优化器 | 反向后 reduce-scatter | 比 FULL_SHARD 更快 |
| `HYBRID_SHARD`（默认） | 全部（跨节点混合） | 针对多节点优化 | 最适合集群 |
| `NO_SHARD` | 无 | 广播 | 单 GPU（无 FSDP） |

**建议**：多节点使用默认的 `HYBRID_SHARD`，单节点多 GPU 使用 `FULL_SHARD`。

### 状态字典类型

| 类型 | 行为 | 使用场景 |
|------|----------|----------|
| `full`（默认） | 在 rank 0 上收集所有分片，保存为单个文件 | 便于部署、推理 |
| `sharded` | 每个 rank 单独保存其分片 | 更快的检查点保存、恢复训练 |

### 自动包装策略

FSDP 基于 `auto_wrap_policy` 包装模型组件：

```python
auto_wrap_policy={Block}  # 包装每个 transformer block
```

这意味着每个 `Block`（transformer 层）在 GPU 之间独立分片。对于 4 个 GPU 上的 32 层模型，每个 GPU 保存约 8 个层的分片。

## Thunder FSDP（高级）

LitGPT 包含实验性的 **Thunder** 扩展，提供增强的 FSDP：

```bash
litgpt pretrain tiny-llama-1.1b \
  --devices 8 \
  --num_nodes 1 \
  --compiler thunder \
  --strategy fsdp
```

### Thunder FSDP 配置

```python
from extensions.thunder.pretrain import ThunderFSDPStrategy

strategy = ThunderFSDPStrategy(
    sharding_strategy="ZERO3",
    bucketing_strategy="BLOCK",
    state_dict_type="full",
    jit=False,
)
```

**额外参数**：
- `sharding_strategy`：`"ZERO3"`（完全分片）、`"ZERO2"`（仅梯度/优化器）
- `bucketing_strategy`：`"BLOCK"`（按块合并操作）、`"LAYER"`（按层）、`"NONE"`（不分桶）
- `jit`：是否应用 `thunder.jit(model)` 进行优化
- `executors`：要启用的 Thunder 执行器元组

**分桶策略**：
- `"BLOCK"`（默认）：合并层块的集合操作 → 更少的通信调用
- `"LAYER"`：按层类合并
- `"NONE"`：不分桶 → 更细粒度但开销更大

## 使用 FSDP 预训练

### 单节点

```bash
litgpt pretrain tiny-llama-1.1b \
  --devices 8 \
  --train.global_batch_size 512 \
  --train.micro_batch_size 8 \
  --data Alpaca2k
```

**内存计算**：
- TinyLlama 1.1B：约 4GB 模型 + 约 4GB 梯度 + 约 8GB 优化器 = 无 FSDP 时每 GPU 16GB
- 使用 FSDP 在 8 个 GPU 上：16GB / 8 = 每 GPU 2GB ✅ 轻松容纳

### 多节点

```bash
# 在 4 个节点上启动，每节点 8 个 GPU（共 32 个）
litgpt pretrain llama-2-7b \
  --devices 8 \
  --num_nodes 4 \
  --train.global_batch_size 1024 \
  --train.micro_batch_size 2 \
  --data RedPajama
```

**内存计算**：
- Llama 2 7B：约 28GB 模型 + 约 28GB 梯度 + 约 56GB 优化器 = 总计 112GB
- 使用 FSDP 在 32 个 GPU 上：112GB / 32 = 每 GPU 3.5GB ✅

## 使用 FSDP 微调

### LoRA 微调（推荐）

对 >7B 模型使用 LoRA 微调配合 FSDP：

```bash
# 在 8 个 GPU 上 LoRA 微调 Llama 2 70B
litgpt finetune_lora meta-llama/Llama-2-70b-hf \
  --devices 8 \
  --data JSON \
  --data.json_path data/alpaca.json \
  --train.global_batch_size 16 \
  --train.micro_batch_size 1 \
  --lora_r 8
```

**为什么 LoRA 配合 FSDP**：
- 基础模型通过 FSDP 分片（内存高效）
- 仅训练 LoRA 适配器（快速）
- 大模型的最佳组合方案

### 全量微调

使用 FSDP 进行全量微调：

```bash
# 在 4 个 GPU 上全量微调 Llama 2 7B
litgpt finetune_full meta-llama/Llama-2-7b-hf \
  --devices 4 \
  --data JSON \
  --data.json_path data/alpaca.json \
  --train.global_batch_size 16 \
  --train.micro_batch_size 1 \
  --train.learning_rate 3e-5
```

## 混合精度

FSDP 可与混合精度配合使用以节省内存并加速：

```bash
# BF16 混合精度（推荐用于 A100/H100）
litgpt pretrain tiny-llama-1.1b \
  --devices 8 \
  --precision bf16-mixed

# FP16 混合精度（兼容 V100）
litgpt pretrain tiny-llama-1.1b \
  --devices 8 \
  --precision 16-mixed
```

**精度选项**：
- `bf16-mixed`：计算用 BF16，主权重用 FP32（最适合 Ampere+）
- `16-mixed`：计算用 FP16，主权重用 FP32（V100）
- `32-true`：完整 FP32（仅用于调试，慢）

## 梯度累积

使用梯度累积模拟更大的批次大小：

```bash
# 使用 micro_batch_size=2 模拟 global_batch_size=512
litgpt pretrain tiny-llama-1.1b \
  --devices 8 \
  --train.global_batch_size 512 \
  --train.micro_batch_size 2
# 每次优化器更新累积 512/(8*2) = 32 步
```

**公式**：
```
梯度累积步数 = global_batch_size / (devices × micro_batch_size)
```

## 内存优化

### 内存不足？尝试这些

1. **增加设备数量**：
   ```bash
   --devices 8  # 而不是 4
   ```

2. **减小微批次大小**：
   ```bash
   --train.micro_batch_size 1  # 而不是 2
   ```

3. **降低精度**：
   ```bash
   --precision bf16-mixed  # 而不是 32-true
   ```

4. **使用 FULL_SHARD**：
   ```python
   strategy = FSDPStrategy(
       sharding_strategy="FULL_SHARD"  # 最大内存节省
   )
   ```

5. **启用激活检查点**（在模型中实现）：
   ```python
   # 在反向传播时重新计算激活值
   # 以计算换内存
   ```

6. **使用 QLoRA**：
   ```bash
   litgpt finetune_lora meta-llama/Llama-2-7b-hf \
     --quantize bnb.nf4 \
     --devices 1  # 量化后可能不需要 FSDP
   ```

## 检查点

### 保存检查点

FSDP 自动处理检查点保存：

```bash
litgpt pretrain tiny-llama-1.1b \
  --devices 8 \
  --out_dir checkpoints/tinyllama-pretrain
# 保存到：checkpoints/tinyllama-pretrain/final/lit_model.pth
```

使用 `state_dict_type="full"`（默认）时，rank 0 组装完整模型并保存为单个文件。

### 恢复训练

```bash
litgpt pretrain tiny-llama-1.1b \
  --devices 8 \
  --resume checkpoints/tinyllama-pretrain/
# 自动加载最新检查点
```

### 转换为 HuggingFace

```bash
python scripts/convert_lit_checkpoint.py \
  --checkpoint_path checkpoints/tinyllama-pretrain/final/lit_model.pth \
  --output_dir models/tinyllama-hf
```

## 性能调优

### 通信后端

LitGPT 使用 NCCL 进行 GPU 通信：

```bash
# 默认（NCCL 自动配置）
litgpt pretrain tiny-llama-1.1b --devices 8

# 显式 NCCL 设置（高级）
NCCL_DEBUG=INFO \
NCCL_IB_DISABLE=0 \
litgpt pretrain tiny-llama-1.1b --devices 8
```

**NCCL 环境变量**：
- `NCCL_DEBUG=INFO`：启用调试日志
- `NCCL_IB_DISABLE=0`：使用 InfiniBand（如可用）
- `NCCL_SOCKET_IFNAME=eth0`：指定网络接口

### 多节点设置

**选项 1：SLURM**

```bash
#!/bin/bash
#SBATCH --nodes=4
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=1

srun litgpt pretrain llama-2-7b \
  --devices 8 \
  --num_nodes 4 \
  --data RedPajama
```

**选项 2：torchrun**

```bash
# 在每个节点上运行：
torchrun \
  --nproc_per_node=8 \
  --nnodes=4 \
  --node_rank=$NODE_RANK \
  --master_addr=$MASTER_ADDR \
  --master_port=29500 \
  -m litgpt pretrain llama-2-7b
```

### 性能分析

启用性能分析以识别瓶颈：

```bash
litgpt pretrain tiny-llama-1.1b \
  --devices 8 \
  --train.max_steps 100 \
  --profile
# 生成性能分析报告
```

## 示例配置

### Llama 2 7B 在 4× A100 (40GB)

```bash
litgpt finetune_lora meta-llama/Llama-2-7b-hf \
  --devices 4 \
  --precision bf16-mixed \
  --train.global_batch_size 64 \
  --train.micro_batch_size 4 \
  --train.max_seq_length 2048 \
  --lora_r 8 \
  --data JSON \
  --data.json_path data/alpaca.json
```

**每 GPU 内存**：约 20GB
**吞吐量**：约 5 samples/sec

### Llama 2 70B 在 8× A100 (80GB)

```bash
litgpt finetune_lora meta-llama/Llama-2-70b-hf \
  --devices 8 \
  --precision bf16-mixed \
  --train.global_batch_size 32 \
  --train.micro_batch_size 1 \
  --train.max_seq_length 2048 \
  --lora_r 8 \
  --data JSON \
  --data.json_path data/alpaca.json
```

**每 GPU 内存**：约 70GB
**吞吐量**：约 1 sample/sec

### Llama 3 405B 在 64× H100 (80GB)

```bash
litgpt finetune_lora meta-llama/Llama-3.1-405B \
  --devices 8 \
  --num_nodes 8 \
  --precision bf16-mixed \
  --train.global_batch_size 128 \
  --train.micro_batch_size 1 \
  --train.max_seq_length 4096 \
  --lora_r 16 \
  --data JSON \
  --data.json_path data/alpaca.json
```

**每 GPU 内存**：约 60GB
**需要**：64 个 H100 GPU（8 节点 × 8 GPU）

## 故障排除

### "CUDA out of memory"

1. 减小 `micro_batch_size`
2. 增加 `devices`（更多分片）
3. 降低 `max_seq_length`
4. 使用 `bf16-mixed` 精度
5. 尝试 QLoRA（`--quantize bnb.nf4`）

### "NCCL error" 或通信缓慢

1. 检查节点间的网络连接
2. 启用 InfiniBand：`NCCL_IB_DISABLE=0`
3. 验证 NCCL 版本：`python -c "import torch; print(torch.cuda.nccl.version())"`
4. 使用 NCCL 测试：`$NCCL_HOME/build/all_reduce_perf -b 8 -e 128M`

### 训练比预期慢

1. 使用 `--profile` 进行性能分析
2. 检查 GPU 利用率：`nvidia-smi dmon`
3. 验证数据加载是否为瓶颈
4. 如果内存允许，增加 `micro_batch_size`
5. 使用带分桶的 Thunder FSDP

## 参考资料

- FSDP 配置：`litgpt/pretrain.py:setup()`
- Thunder FSDP：`extensions/thunder/pretrain.py`
- 内存优化指南：`tutorials/oom.md`
- Lightning Fabric 文档：https://lightning.ai/docs/fabric/
