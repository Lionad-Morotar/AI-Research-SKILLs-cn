# 参考：`torch.distributed.fsdp.fully_shard` API (FSDP2)

**来源（官方）：** PyTorch 文档 — `torch.distributed.fsdp.fully_shard`
https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html
创建：2024年12月4日 • 最后更新：2025年10月13日

## 关键事实（根据 API 文档改写）

### 用户约定要点
- `fully_shard(model)` 在初始化时将 `model.parameters()` 转换为 **DTensor**，然后在前向/反向传播前挂载 **全聚合（all-gather）** 钩子，在之后挂载 **释放/重新分片** 钩子。
- 优化器 **必须使用 DTensor 参数初始化**，且 step 必须在 DTensor 上执行。
- 调用 `model(input)`（而非 `model.forward(input)`）以确保钩子执行；否则需显式调用 `unshard()` 或为 forward 方法注册钩子。
- **自底向上**应用 `fully_shard`：先分片子模块，再分片根模块，以形成高效的通信组并支持重叠。
- `fully_shard` 将模块类型与 `FSDPModule` 原地"合并"，启用 `unshard()` / `reshard()` 等方法。

> 简短摘录（<= 25 词）："用户通常不应仅对最顶层的根模块调用 fully_shard()。"

### 签名与核心参数
`fully_shard(module, *, mesh=None, reshard_after_forward=None, shard_placement_fn=None, mp_policy=MixedPrecisionPolicy(...), offload_policy=OffloadPolicy(), ignored_params=None)`

- **mesh**（`DeviceMesh`）：
  - 1D mesh ⇒ "经典" FSDP 分片，放置方式 `(Shard(0),)`
  - 2D mesh ⇒ 混合分片（HSDP）：在一个维度上分片，在另一个维度上复制，放置方式 `(Replicate(), Shard(0))`
- **reshard_after_forward**：
  - `True`：前向传播后释放未分片的参数（反向传播时重新全聚合）
  - `False`：前向传播后保留未分片的参数（避免反向传播全聚合）
  - `None`：非根模块默认为 `True`，根模块默认为 `False`
  - `int`：前向传播后重新分片到更小的 world-size（必须能整除分片维度大小）
- **shard_placement_fn**：覆盖按参数的分片维度（非 dim-0 时需要均匀分片）
- **ignored_params**：不分片/不移动/不归约的参数

## 混合精度与卸载策略类（同一文档页面）

### `MixedPrecisionPolicy`
控制：
- `param_dtype`：前向/反向传播期间未分片参数使用的 dtype
- `reduce_dtype`：梯度归约使用的 dtype
- `output_dtype`：前向输出使用的 dtype
- `cast_forward_inputs`：是否将前向输入转换为 `param_dtype`

### `OffloadPolicy` 和 `CPUOffloadPolicy`
OffloadPolicy 控制：
- `param_device` / `reduce_device` / `output_device`（对于 CPU 卸载策略，还包括 `optimizer_state_device`）

## 对智能体的实用建议
- **自底向上分片**不是可选的：它影响分组和内存/性能。
- **不要绕过钩子**：直接使用 `model.forward` 会破坏全聚合调度。
- **优化器构造顺序很重要**：在 `fully_shard` 之后构造优化器。
