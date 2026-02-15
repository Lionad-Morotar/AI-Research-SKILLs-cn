# 并行策略指南

Megatron-Core 并行完整指南：何时使用每种策略、性能特征和配置示例。

## 并行类型

### 1. 数据并行（DP）

**工作原理**：在每个 GPU 上复制完整模型，分割数据批次，同步梯度。

**内存**：效率低 - 完整模型复制
**通信**：低 - 仅梯度（all-reduce）
**可扩展性**：适合小模型

**何时使用**：
- 适合单个 GPU 的 <1B 参数模型
- 有大量 GPU 可用
- 模型复杂度有限

**配置**：
```bash
# 8 个 GPU，无模型并行
torchrun --nproc_per_node=8 train.py \
  --tensor-model-parallel-size 1 \
  --pipeline-model-parallel-size 1
# 隐式 DP = 8
```

**性能**：
- 小模型接近线性扩展
- 8×A100 上的 7B 模型：约 90% 效率

### 2. 张量并行（TP）

**工作原理**：跨 GPU 分割单个层/张量（权重矩阵的列/行分区）。

**内存**：优秀 - 每个 GPU 减少 1/N
**通信**：非常高 - 每层后 all-reduce
**可扩展性**：单节点内最多 8 个 GPU（需要 NVLink）

**何时使用**：
- >10B 参数的模型
- 拥有 NVLink 连接的 GPU
- 单节点内（跨节点网络延迟会破坏性能）

**配置**：
```bash
# 使用 TP 将模型分割到 4 个 GPU
torchrun --nproc_per_node=4 train.py \
  --tensor-model-parallel-size 4
```

**性能**：
- **1 节点（8 GPU，NVLink）**：85-95% 效率
- **跨节点**：<50% 效率（避免）

**内存节省**：
```
LLaMA 70B 不使用 TP：140GB（无法放入 80GB GPU）
LLaMA 70B 使用 TP=4：每个 GPU 35GB（轻松放入）
```

**通信量**（70B 模型）：
- 每层：约 20GB all-reduce
- 80 层 × 20GB = 1.6TB 总流量
- 使用 NVLink（600GB/s）：可管理
- 使用以太网（100Gb/s = 12.5GB/s）：太慢

### 3. 流水线并行（PP）

**工作原理**：将模型层划分为阶段，将阶段分配给不同 GPU，以流水线方式处理微批量。

**内存**：非常高 - 均匀分割层
**通信**：低-中 - 仅阶段间激活
**可扩展性**：跨节点良好

**流水线调度**：

**GPipe**（简单但低效）：
```
GPU0: F F F F ........ B B B B
GPU1: .... F F F F .... B B B B
GPU2: ........ F F F F B B B B
```
气泡：50% 空闲时间

**1F1B**（一前向一反向）：
```
GPU0: F F F F B B B B B B B B
GPU1: .. F F F F B B B B B B B B
GPU2: .... F F F F B B B B B B B B
```
气泡：约 25% 空闲 time

**交错 1F1B**（最佳）：
```
GPU0: F1 F2 F3 F4 B1 B2 B3 B4 ...
GPU1: F1 F2 F3 F4 B1 B2 B3 B4 ...
```
气泡：5-10% 空闲 time

**何时使用**：
- >70B 参数的模型
- 多节点训练
- 节点内带宽有限

**配置**：
```bash
# 4 阶段流水线
torchrun --nproc_per_node=8 --nnodes=4 train.py \
  --pipeline-model-parallel-size 4 \
  --num-layers 80 \
  --num-layers-per-virtual-pipeline-stage 2  # 交错
```

**性能**：
- 交错调度：90-95% 效率
- 标准 1F1B：75-85% 效率

### 4. 序列并行（SP）

**工作原理**：跨张量并行 GPU 分割序列维度，减少激活内存。

**内存**：按 TP 因子减少激活
**通信**：与 TP 相同（已使用 all-reduce）
**可扩展性**：与 TP 绑定

**何时使用**：
- 长序列（>4K tokens）
- 已使用 TP
- 激活内存是瓶颈

**配置**：
```bash
torchrun --nproc_per_node=8 train.py \
  --tensor-model-parallel-size 4 \
  --sequence-parallel  # 需要 TP > 1
```

**内存节省**：
```
70B 模型，4K 序列，TP=4：
不使用 SP：每个 GPU 48GB 激活
使用 SP：每个 GPU 12GB 激活
节省：75%
```

### 5. 上下文并行（CP）

**工作原理**：使用 Ring Attention 跨 GPU 分割超长序列。

**内存**：减少 KV 缓存和激活
**通信**：中 - ring 通信模式
**可扩展性**：适合 >8K 序列

**何时使用**：
- 序列 > 8K tokens
- 长上下文模型（>32K）
- KV 缓存内存瓶颈

**配置**：
```bash
torchrun --nproc_per_node=8 train.py \
  --context-parallel-size 2 \
  --seq-length 32768  # 32K tokens
```

**内存节省**（32K 序列）：
```
不使用 CP：64GB KV 缓存
使用 CP=4：每个 GPU 16GB KV 缓存
```

### 6. 专家并行（EP）

**工作原理**：对于 MoE 模型，将不同专家分布到 GPU 上。

**内存**：优秀 - 每个 GPU 仅存储 1/N 专家
**通信**：低 - 仅将 token 路由到专家
**可扩展性**：与专家数量匹配

**何时使用**：
- 混合专家模型
- 希望在不增加内存成本的情况下增加模型容量
- 拥有 ≥8 个 GPU

**配置**：
```bash
# Mixtral 8x7B：8 个专家
torchrun --nproc_per_node=8 train.py \
  --expert-model-parallel-size 4 \
  --num-experts 8 \
  --tensor-model-parallel-size 2
```

**内存**（Mixtral 8×7B）：
```
不使用 EP：8 个专家 × 7B = 56GB
使用 EP=4：2 个专家 × 7B = 14GB
节省：75%
```

## 组合并行策略

### 3D 并行（TP + PP + DP）

大模型的标准配置。

**64 GPU 上的 LLaMA 3 70B**：
```bash
TP=4  # 每个节点内
PP=4  # 跨节点
DP=4  # 剩余维度
总计 = 4 × 4 × 4 = 64 GPU
```

**每个 GPU 内存**：70B / 4 (TP) / 4 (PP) = 4.4B 参数 ≈ 20GB

**配置**：
```bash
torchrun --nproc_per_node=8 --nnodes=8 train.py \
  --tensor-model-parallel-size 4 \
  --pipeline-model-parallel-size 4
  # DP 是隐式的：64 / (4*4) = 4
```

### 4D 并行（TP + PP + DP + CP）

用于超大模型或长上下文。

**256 GPU 上的 LLaMA 3 405B**：
```bash
TP=8   # 最大 NVLink
PP=8   # 跨节点
CP=2   # 长序列
DP=2   # 剩余
总计 = 8 × 8 × 2 × 2 = 256 GPU
```

**配置**：
```bash
torchrun --nproc_per_node=8 --nnodes=32 train.py \
  --tensor-model-parallel-size 8 \
  --pipeline-model-parallel-size 8 \
  --context-parallel-size 2
```

### 4D + EP（5D 并行）

用于稀疏 MoE 模型。

**1024 GPU 上的 DeepSeek-V3 671B（37B 激活）**：
```bash
TP=2   # 受激活参数限制
PP=16  # 多阶段
EP=64  # 256 专家 / 每个 GPU 4 专家
DP=2   # 小数据并行
总计 = 2 × 16 × 64 × 2 = 4096（实际使用 1024）
```

## 决策指南

### 按模型大小

| 模型大小 | GPU 数量 | 推荐策略 |
|------------|------|---------------------|
| <1B | 1-8 | 仅 DP |
| 1-10B | 8-16 | TP=2-4 + DP |
| 10-70B | 16-64 | TP=4 + PP=2-4 + DP |
| 70-175B | 64-256 | TP=8 + PP=4-8 + DP |
| 175-500B | 256-1024 | TP=8 + PP=8-16 + CP=2 + DP |
| 500B+ | 1024+ | 4D 或 5D（带 EP） |

### 按硬件拓扑

**单节点（8 GPU 带 NVLink）**：
```bash
# 最多 70B
TP=8  # 使用所有 NVLink 带宽
```

**多节点（InfiniBand）**：
```bash
# 最小化跨节点通信
TP=8      # 仅节点内
PP=N      # 跨节点
DP=剩余
```

**网络有限（以太网）**：
```bash
# 避免跨节点 TP
TP=1-4    # 节点内
PP=many   # PP 通信低
```

### 按序列长度

| 序列 | 并行策略 |
|----------|------------|
| <2K | 标准（TP + PP + DP） |
| 2K-8K | + SP（序列并行） |
| 8K-32K | + CP=2（上下文并行） |
| 32K+ | + CP=4-8 |

## 性能特征

### 通信量（每次迭代）

**数据并行**：O(model_size) - all-reduce 梯度
**张量并行**：O(model_size × layers) - 每层 all-reduce
**流水线并行**：O(batch × hidden × layers/stages) - 仅激活
**上下文并行**：O(sequence × hidden) - ring 通信

### 内存分解（70B 模型示例）

不使用并行：
```
模型参数：140GB (FP16)
梯度：140GB
优化器状态：280GB (Adam)
激活：48GB（batch=1，seq=4K）
总计：608GB（无法放入！）
```

使用 TP=4, PP=4, DP=4（64 GPU）：
```
参数：140GB / 4 / 4 = 每个 GPU 8.75GB
梯度：每个 GPU 8.75GB
优化器：每个 GPU 17.5GB
激活：48GB / 4 / 4 = 每个 GPU 3GB
总计：每个 GPU 约 38GB（可放入 A100 80GB）
```

## 最佳实践

1. **在单节点内从 TP 开始**
   ```bash
   --tensor-model-parallel-size 8  # 使用所有 NVLink
   ```

2. **为跨节点扩展添加 PP**
   ```bash
   --pipeline-model-parallel-size 4
   --num-layers-per-virtual-pipeline-stage 2  # 交错
   ```

3. **使用 TP 时启用 SP**
   ```bash
   --sequence-parallel  # 免费的激活节省
   ```

4. **为长序列使用 CP**
   ```bash
   --context-parallel-size 2  # 如果 seq_len > 8K
   ```

5. **避免跨节点 TP**（网络延迟会破坏性能）

6. **将 TP 与 GPU 拓扑匹配**（8 GPU 节点使用 TP=8）

7. **分析第一次迭代**以检查内存和通信：
   ```bash
   --profile  # 启用分析
   --profile-ranks 0  # 仅分析第一个 rank
   ```

## 故障排除

**高通信开销（低 MFU）**：
- 减少 TP 程度（特别是跨节点）
- 改为增加 PP 程度
- 启用交错流水线调度

**内存不足**：
- 增加 TP/PP（更多地分割模型）
- 启用梯度检查点：
  ```bash
  --recompute-granularity full
  --recompute-method block
  ```
- 减少微批量大小

**流水线气泡（低 GPU 利用率）**：
- 使用交错调度：
  ```bash
  --num-layers-per-virtual-pipeline-stage 2
  ```
- 增加微批量数量：
  ```bash
  --global-batch-size 1024
  --micro-batch-size 1  # 更多微批量 = 更小气泡
  ```

**MoE 负载不均衡**：
- 调整负载均衡：
  ```bash
  --moe-router-load-balancing-type aux_loss
  --moe-aux-loss-coeff 0.01
  ```
- 增加专家并行程度：
  ```bash
  --expert-model-parallel-size 8  # 每个 GPU 更多专家
  ```
