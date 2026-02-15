# TorchTitan 中的 Float8 训练

对于 GEMM 足够大的模型，当 FP8 张量核心加速超过动态量化开销时，Float8 训练可提供显著的加速效果。

## 硬件要求

- NVIDIA H100 或更新的 GPU（FP8 Tensor Cores）
- 用于 MXFP8 训练的 Blackwell GPU

## 安装

```bash
USE_CPP=0 pip install git+https://github.com/pytorch/ao.git
```

## 使用方法：张量级缩放

标准 Float8 配合张量级动态缩放：

```bash
CONFIG_FILE="./torchtitan/models/llama3/train_configs/llama3_8b.toml" ./run_train.sh \
  --model.converters="quantize.linear.float8" \
  --quantize.linear.float8.enable_fsdp_float8_all_gather \
  --quantize.linear.float8.precompute_float8_dynamic_scale_for_fsdp \
  --compile.enable
```

### 关键参数

| 参数 | 描述 |
|------|------|
| `--model.converters="quantize.linear.float8"` | 将 `nn.Linear` 替换为 `Float8Linear` |
| `--quantize.linear.float8.enable_fsdp_float8_all_gather` | 以 float8 通信以节省带宽 |
| `--quantize.linear.float8.precompute_float8_dynamic_scale_for_fsdp` | 对所有 AMAX/scale 进行单次 all-reduce |
| `--compile.enable` | 必需 - 融合 float8 缩放/转换内核 |

## 使用方法：行级缩放

比张量级缩放精度更高：

```bash
CONFIG_FILE="./torchtitan/models/llama3/train_configs/llama3_8b.toml" ./run_train.sh \
  --model.converters="quantize.linear.float8" \
  --quantize.linear.float8.recipe_name rowwise \
  --compile.enable
```

## 过滤层

并非所有层都能从 Float8 中受益。过滤小层：

```bash
--quantize.linear.float8.filter_fqns="attention.wk,attention.wv,output"
```

### 自动过滤

自动跳过太小而无法受益的层：

```bash
--quantize.linear.float8.filter_fqns="auto_filter_small_kn"
```

阈值基于 H100 微基准测试，其中加速 > 开销。

## TOML 配置

```toml
[model]
converters = ["quantize.linear.float8"]

[quantize.linear.float8]
enable_fsdp_float8_all_gather = true
precompute_float8_dynamic_scale_for_fsdp = true
filter_fqns = ["output", "auto_filter_small_kn"]

[compile]
enable = true
components = ["model", "loss"]
```

## Float8 如何与分布式训练配合工作

### 单设备

在前向传播内部将输入和权重转换为 float8，然后调用 `torch._scaled_mm`：

```python
# Float8 矩阵乘法需要 scale
torch._scaled_mm(input_fp8, weight_fp8, scale_a=scale_input, scale_b=scale_weight)
```

### FSDP + Float8

1. 将分片的高精度权重（每个 rank 1/N）转换为 float8
2. 执行 float8 all-gather（相比 bf16/fp32 节省带宽）
3. 跨 rank 通信 `max(abs)` 以计算 scale
4. 前向传播开始时，准备好未分片的 float8 权重

**净收益**：Float8 all-gather + amax 通信可以优于 bf16/fp32 all-gather，具体取决于 world size 和消息大小。

### TP + Float8

- **输入**：将分片输入转换为 float8，以 float8 进行 all-gather
- **权重**：为分片权重通信 `max(abs)`
- **矩阵乘法**：Float8 输入（未分片）x float8 权重（分片），使用全局 scale

## 缩放策略

| 策略 | 状态 | 描述 |
|------|------|------|
| 张量级动态 | 稳定 | 每个张量单个 scale |
| 行级动态 | Alpha | 每行一个 scale，精度更高 |

## 性能提升

基于 H100 基准测试：

| 配置 | TPS/GPU | 相比基线 |
|------|---------|----------|
| 仅 FSDP | 5,762 | - |
| FSDP + compile | 6,667 | +16% |
| FSDP + compile + Float8 | 8,532 | +48% |

## 确定 Float8 收益

查看 [torchao 微基准测试](https://github.com/pytorch/ao/tree/main/torchao/float8#performance)了解不同 M、N、K 大小下"layer norm => linear => sigmoid"的前向+反向传播加速情况。

经验法则：K、N > 4096 的 GEMM 通常能从 Float8 中受益。

## MXFP8 训练（Blackwell）

对于 NVIDIA Blackwell GPU，TorchTitan 支持用于密集模型和 MoE 模型的 MXFP8（Microscaling FP8）。详情请参见 [docs/mxfp8.md](https://github.com/pytorch/torchtitan/blob/main/docs/mxfp8.md)。
