# TorchTitan 中的 FSDP2

## 为什么选择 FSDP2？

FSDP2 是对 PyTorch 全分片数据并行（Fully Sharded Data Parallel，FSDP）API 的重写，移除了 `FlatParameter` 抽象，以实现更好的可组合性和更简单的实现。

### 相比 FSDP1 的关键改进

- **基于 DTensor 的分片**：分片后的参数是 dim-0 上的 `DTensor`，便于操作且支持无通信的分片状态字典
- **更好的内存管理**：通过避免 `recordStream` 实现确定性和更低的 GPU 内存占用（降低 7%）
- **简化的 API**：参数更少，无包装类

### 性能表现

在 8x H100 上运行 Llama-7B 时，FSDP2 相比 FSDP1 实现了更高的 MFU，同时峰值内存降低 7%，损失曲线一致。

## API 参考

```python
from torch.distributed._composable.fsdp import fully_shard, MixedPrecisionPolicy, OffloadPolicy

@contract(state_cls=FSDPState)
def fully_shard(
    module: nn.Module,
    *,
    mesh: Optional[DeviceMesh] = None,
    reshard_after_forward: Union[bool, int] = True,
    mp_policy: MixedPrecisionPolicy = MixedPrecisionPolicy(),
    offload_policy: OffloadPolicy = OffloadPolicy(),
) -> nn.Module:
```

## 分片策略（ZeRO 等效配置）

| FSDP2 配置 | FSDP1 等效 | DeepSpeed |
|---------------------|------------------|-----------|
| 1D mesh + `reshard_after_forward=True` | FULL_SHARD | ZeRO-3 |
| 1D mesh + `reshard_after_forward=False` | SHARD_GRAD_OP | ZeRO-2 |
| 2D mesh + `reshard_after_forward=True` | HYBRID_SHARD | MiCS |
| 1D/2D mesh + `reshard_after_forward=8` (int) | - | ZeRO++ hpZ |

## Meta 设备初始化

FSDP2 支持在分片_之后_将张量实例化到 GPU：

```python
# 在 meta 设备上初始化（无内存占用）
with torch.device("meta"):
    model = Transformer()

# 应用 FSDP2 分片
for module in model.modules():
    if isinstance(module, TransformerBlock):
        fully_shard(module)
fully_shard(model)

# 参数仍在 meta 设备上
for tensor in itertools.chain(model.parameters(), model.buffers()):
    assert tensor.device == torch.device("meta")

# 在 GPU 上分配分片参数
model.to_empty(device="cuda")

# 初始化权重
model.init_weights()
```

## 状态字典差异

| 操作 | FSDP1 | FSDP2 |
|-----------|-------|-------|
| `model.state_dict()` | 完整状态字典 | 分片状态字典（无通信） |
| `optim.state_dict()` | 本地状态字典 | 分片状态字典（无通信） |
| `summon_full_params()` | 支持 | 使用 `DTensor` API 如 `full_tensor()` |
| 梯度裁剪 | `FSDP.clip_grad_norm_()` | `nn.utils.clip_grad_norm_()` |

## 混合精度

```python
from torch.distributed._composable.fsdp import MixedPrecisionPolicy

mp_policy = MixedPrecisionPolicy(
    param_dtype=torch.bfloat16,
    reduce_dtype=torch.float32,
    output_dtype=torch.bfloat16,
    cast_forward_inputs=True,
)

fully_shard(model, mp_policy=mp_policy)
```

## HSDP（混合分片数据并行）

用于复制 + 分片的 2D 并行：

```python
from torch.distributed.device_mesh import init_device_mesh

# 跨 4 个组复制，每组 8 个 GPU 内分片
mesh = init_device_mesh("cuda", (4, 8), mesh_dim_names=("replicate", "shard"))

fully_shard(model, mesh=mesh)
```

## TorchTitan 配置

```toml
[parallelism]
# FSDP 分片度（-1 = 自动，使用所有可用 GPU）
data_parallel_shard_degree = -1

# HSDP 复制度（1 = 纯 FSDP，>1 = HSDP）
data_parallel_replicate_degree = 1
```

## 从 FSDP1 移除的参数

以下 FSDP1 参数不再需要：

- `auto_wrap_policy`：直接对模块应用 `fully_shard`
- `backward_prefetch`：始终使用 BACKWARD_PRE
- `param_init_fn`：使用 meta 设备初始化
- `device_id`：自动使用 mesh 的设备
- `sync_module_states`：DTensor 不需要
- `limit_all_gathers`：新的内存管理不需要
- `use_orig_params`：始终为 true（无 FlatParameter）
