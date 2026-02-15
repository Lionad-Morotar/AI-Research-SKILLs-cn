---
name: training-llms-megatron
description: 使用 NVIDIA Megatron-Core 训练大型语言模型（2B-462B 参数），支持高级并行策略。适用于训练超过 10 亿参数的模型、需要最大化 GPU 效率（H100 上达到 47% MFU），或需要张量/流水线/序列/上下文/专家并行。Nemotron、LLaMA、DeepSeek 使用的生产级框架。
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [Megatron-Core, Large-Scale Training, NVIDIA, Tensor Parallelism, Pipeline Parallelism, Model Parallelism, H100, Distributed Training, Production]
dependencies: [megatron-core, torch, apex, transformer-engine]
---

# Megatron-Core - 大规模大语言模型训练

## 快速开始

Megatron-Core 通过高级并行策略，在 H100 GPU 上以高达 47% 的模型 FLOP 利用率训练 2B 到 462B 参数的大语言模型。

**安装**:
```bash
# Docker（推荐）
docker run --gpus all -it --rm nvcr.io/nvidia/pytorch:25.04-py3

# 或 pip
pip install megatron-core
```

**简单的分布式训练**:
```bash
# 使用数据并行在 2 个 GPU 上训练
torchrun --nproc_per_node=2 examples/run_simple_mcore_train_loop.py

# 或 LLaMA-3 8B 训练
./examples/llama/train_llama3_8b_fp8.sh
```

## 常用工作流

### 工作流 1：使用 3D 并行训练 LLaMA 风格模型

复制此检查清单：

```
LLaMA 训练设置：
- [ ] 第 1 步：选择并行配置
- [ ] 第 2 步：配置训练超参数
- [ ] 第 3 步：启动分布式训练
- [ ] 第 4 步：监控性能指标
```

**第 1 步：选择并行配置**

模型规模决定并行策略：

| 模型规模 | GPU 数量 | 张量并行 | 流水线并行 | 数据并行 | 上下文并行 |
|------------|------|-----------------|-------------------|---------------|------------------|
| 7B | 8 | 1 | 1 | 8 | 1 |
| 13B | 8 | 2 | 1 | 4 | 1 |
| 70B | 64 | 4 | 4 | 4 | 1 |
| 405B | 128 | 8 | 8 | 2 | 2 |

**第 2 步：配置训练超参数**

```bash
#!/bin/bash
# train_llama_70b.sh

GPUS_PER_NODE=8
NNODES=8  # 共 64 个 GPU
TP=4      # 张量并行
PP=4      # 流水线并行
CP=1      # 上下文并行

# LLaMA 70B 配置
MODEL_SIZE=70  # 十亿参数
HIDDEN_SIZE=8192
NUM_LAYERS=80
NUM_HEADS=64
SEQ_LENGTH=4096

# 训练超参数
MICRO_BATCH=1
GLOBAL_BATCH=1024
LR=3e-4

torchrun \
  --nproc_per_node=$GPUS_PER_NODE \
  --nnodes=$NNODES \
  pretrain_gpt.py \
  --tensor-model-parallel-size $TP \
  --pipeline-model-parallel-size $PP \
  --context-parallel-size $CP \
  --sequence-parallel \
  --num-layers $NUM_LAYERS \
  --hidden-size $HIDDEN_SIZE \
  --num-attention-heads $NUM_HEADS \
  --seq-length $SEQ_LENGTH \
  --max-position-embeddings $SEQ_LENGTH \
  --micro-batch-size $MICRO_BATCH \
  --global-batch-size $GLOBAL_BATCH \
  --lr $LR \
  --train-iters 100000 \
  --lr-decay-style cosine \
  --lr-warmup-iters 2000 \
  --weight-decay 0.1 \
  --clip-grad 1.0 \
  --bf16 \
  --use-mcore-models \
  --transformer-impl transformer_engine \
  --data-path /path/to/data \
  --vocab-file /path/to/vocab.json \
  --merge-file /path/to/merges.txt
```

**第 3 步：启动分布式训练**

```bash
# 单节点（8 个 GPU）
bash train_llama_70b.sh

# 使用 SLURM 多节点
sbatch --nodes=8 --gpus-per-node=8 train_llama_70b.sh
```

**第 4 步：监控性能指标**

需要跟踪的关键指标：
```
模型 FLOP 利用率 (MFU)：H100 上目标 >40%
吞吐量：Tokens/sec/GPU
内存使用：70B 模型每 GPU <80GB
损失：应稳定下降
```

### 工作流 2：配置混合专家 (MoE) 训练

适用于 Mixtral 等稀疏 MoE 模型。

```
MoE 训练：
- [ ] 第 1 步：配置专家并行
- [ ] 第 2 步：设置 MoE 超参数
- [ ] 第 3 步：使用 EP 启动训练
```

**第 1 步：配置专家并行**

```bash
# Mixtral 8x7B 示例
TENSOR_PARALLEL=2
PIPELINE_PARALLEL=1
EXPERT_PARALLEL=4  # 将 8 个专家分布到 4 个 GPU
DATA_PARALLEL=4

TOTAL_GPUS=$((TENSOR_PARALLEL * PIPELINE_PARALLEL * EXPERT_PARALLEL * DATA_PARALLEL))
# = 2 * 1 * 4 * 4 = 32 个 GPU
```

**第 2 步：设置 MoE 超参数**

```bash
torchrun \
  --nproc_per_node=8 \
  pretrain_gpt.py \
  --tensor-model-parallel-size 2 \
  --pipeline-model-parallel-size 1 \
  --expert-model-parallel-size 4 \
  --num-experts 8 \
  --moe-router-topk 2 \
  --moe-router-load-balancing-type aux_loss \
  --moe-aux-loss-coeff 0.01 \
  --hidden-size 4096 \
  --num-layers 32 \
  --num-attention-heads 32 \
  --seq-length 4096 \
  --max-position-embeddings 4096 \
  --bf16 \
  --use-mcore-models \
  --transformer-impl transformer_engine \
  --data-path /path/to/data \
  --vocab-file /path/to/vocab.json \
  --merge-file /path/to/merges.txt
```

**第 3 步：使用 EP 启动训练**

专家并行将不同的专家分布到各个 GPU，在保持容量的同时减少内存。

```
无 EP 内存：8 个专家 × 7B = 56GB/GPU
EP=4 内存：2 个专家 × 7B = 14GB/GPU
节省：75% 内存减少
```

### 工作流 3：优化以获得最大吞吐量

在 H100 上实现 47% MFU。

```
性能优化：
- [ ] 第 1 步：启用 Flash Attention
- [ ] 第 2 步：使用 FP8 精度 (H100)
- [ ] 第 3 步：优化 micro-batch 大小
- [ ] 第 4 步：调整并行度
```

**第 1 步：启用优化**

```bash
--use-mcore-models  # 使用 Megatron Core 模型
--transformer-impl transformer_engine  # 使用 Transformer Engine
--sequence-parallel  # 减少激活内存（与 TP 配合使用）
```

**第 2 步：使用 FP8 精度（仅限 H100）**

```bash
--fp8-hybrid  # FP8 混合精度训练
# Transformer Engine 自动处理 FP8
```

结果：H100 上相比 BF16 提升 1.5-2 倍速度。

**第 3 步：优化 micro-batch 大小**

找到能放入内存的最大 micro-batch：

```bash
# 从 1 开始，逐步增加直到 OOM
for MBS in 1 2 4 8; do
  echo "Testing micro-batch-size=$MBS"
  torchrun ... --micro-batch-size $MBS
done
```

典型值：
- 7B 模型：4-8
- 70B 模型：1-2
- 405B 模型：1

**第 4 步：调整并行度**

经验法则：
```
张量并行：使用 ≤8（受节点内 NVLink 限制）
流水线并行：用于 >70B 模型
上下文并行：用于序列长度 >8K tokens
数据并行：填充剩余 GPU
```

128 个 H100 上训练 405B 示例：
```
TP=8 (1 个节点)
PP=8 (跨节点)
CP=2 (长序列)
DP=1
总计 = 8 × 8 × 2 × 1 = 128 个 GPU
```

## 何时使用 vs 替代方案

**使用 Megatron-Core 的场景：**
- 训练超过 100 亿参数的模型
- 需要最大化效率（目标 >40% MFU）
- 使用 NVIDIA GPU（A100、H100）
- 大规模生产训练
- 需要精细的并行控制

**使用替代方案：**
- **PyTorch FSDP**：模型 <70B，API 更简单，PyTorch 原生
- **DeepSpeed**：设置更简单，适合 <100B 模型
- **HuggingFace Accelerate**：原型开发，简单工作流
- **LitGPT**：教学用途，单文件实现

## 常见问题

**问题：GPU 利用率低（<30% MFU）**

原因：
1. Micro-batch 太小
2. 并行开销过大
3. 未使用 Flash Attention

解决方案：
```bash
# 增加 micro-batch
--micro-batch-size 4  # 原来是 1

# 启用优化
--use-flash-attn
--sequence-parallel

# 如果 TP >8 则减少
--tensor-model-parallel-size 4  # 原来是 16
```

**问题：内存不足**

使用以下方式减少内存：
```bash
--tensor-model-parallel-size 2  # 将模型分割到多个 GPU
--recompute-granularity full  # 梯度检查点
--recompute-method block  # 检查点 transformer 块
--recompute-num-layers 1  # 检查点每一层
```

或使用 CPU/NVMe 卸载：
```bash
--cpu-optimizer  # 将优化器卸载到 CPU
--cpu-optimizer-type ADAM  # CPU Adam 变体
```

**问题：训练速度低于预期**

检查：
1. **网络瓶颈**：确保启用 InfiniBand/NVLink
2. **流水线气泡**：使用交错流水线调度
   ```bash
   --num-layers-per-virtual-pipeline-stage 2
   ```
3. **数据加载**：使用快速数据加载器
   ```bash
   --dataloader-type cyclic
   ```

**问题：损失发散**

稳定训练：
```bash
--lr-warmup-iters 2000  # 更长的预热
--clip-grad 1.0  # 梯度裁剪
--init-method-std 0.006  # 更小的初始化
--attention-dropout 0.0  # 注意力中无 dropout
--hidden-dropout 0.0  # FFN 中无 dropout
```

## 高级主题

**并行策略**：详见 [references/parallelism-guide.md](references/parallelism-guide.md)，包含 TP/PP/DP/CP/EP 的详细比较、性能分析及使用场景。

**性能基准**：详见 [references/benchmarks.md](references/benchmarks.md)，包含不同模型规模和 GPU 配置的 MFU 数据。

**生产配置**：详见 [references/production-examples.md](references/production-examples.md)，包含 LLaMA 3 405B、Nemotron-4 340B 和 DeepSeek-V3 671B 的真实配置。

**训练配方**：详见 [references/training-recipes.md](references/training-recipes.md)，包含 GPT/LLaMA/Mixtral 架构的完整超参数配置。

## 硬件要求

- **GPU**：NVIDIA Ampere+（A100、H100、B200）
  - Turing 可用但较慢
  - FP8 需要 Hopper/Ada/Blackwell
- **网络**：多节点需要 InfiniBand 或 400Gb+ 以太网
- **每 GPU 内存**：
  - 7B 模型：40GB+
  - 70B 模型：80GB（TP=4）
  - 405B 模型：80GB（TP=8, PP=8）
- **存储**：快速 NVMe 用于检查点（70B+ 模型需要 1TB+）

## 资源

- 文档：https://docs.nvidia.com/megatron-core/
- GitHub：https://github.com/NVIDIA/Megatron-LM
- 论文：
  - "Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism" (2019)
  - "Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM" (2021)
- NeMo Framework：https://docs.nvidia.com/nemo-framework/（基于 Megatron-Core 构建）


