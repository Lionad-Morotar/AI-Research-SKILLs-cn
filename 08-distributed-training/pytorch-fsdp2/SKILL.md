---
name: pytorch-fsdp2
description: 为训练脚本添加 PyTorch FSDP2 (fully_shard) 支持，包含正确的初始化、分片、混合精度/卸载配置以及分布式检查点。当模型超出单 GPU 内存或需要基于 DTensor 的 DeviceMesh 分片时使用。
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [PyTorch, FSDP2, Fully Sharded Data Parallel, Distributed Training, DTensor, Device Mesh, Sharded Checkpointing, Mixed Precision, Offload, Torch Distributed]
dependencies: [torch]
---

# Skill: 在训练脚本中正确使用 PyTorch FSDP2 (`fully_shard`)

本 skill 教导编码智能体如何为训练循环**添加 PyTorch FSDP2**，包含正确的初始化、分片、混合精度/卸载配置以及检查点。

> PyTorch 中的 FSDP2 主要通过 `torch.distributed.fsdp.fully_shard` 及其原地添加到模块上的 `FSDPModule` 方法暴露。参见：`references/pytorch_fully_shard_api.md`、`references/pytorch_fsdp2_tutorial.md`。

---

## 何时使用此 skill

在以下情况使用 FSDP2：
- 你的模型**无法放入**单个 GPU（参数 + 梯度 + 优化器状态）。
- 你想要一种基于 DTensor 的按参数分片的急切模式分片方法（比 FSDP1 更易检查、分片状态字典更简单）。
- 你后续可能需要使用 **DeviceMesh** 将 DP 与**张量并行**组合。

在以下情况避免（或谨慎）使用：
- 你需要跨 PyTorch 版本的严格向后兼容检查点（DCP 对此有警告）。
- 你被迫使用没有 FSDP2 技术栈的旧版 PyTorch。

## 替代方案（当 FSDP2 不是最佳选择时）

- **DistributedDataParallel (DDP)**：当你想要经典的分布式数据并行训练时，使用标准的数据并行包装器。
- **FullyShardedDataParallel (FSDP1)**：当你想要在数据并行工作进程间进行参数分片时，使用原始的 FSDP 包装器。

参考：`references/pytorch_ddp_notes.md`、`references/pytorch_fsdp1_api.md`。

---

## 智能体必须遵循的约定

1. **使用 `torchrun` 启动**并为每个进程设置 CUDA 设备（通常通过 `LOCAL_RANK`）。
2. **自底向上应用 `fully_shard()`**，即在根模块之前先分片子模块（如 Transformer 块）。
3. **调用 `model(input)`**，而非 `model.forward(input)`，这样 FSDP2 的钩子才能运行（除非你显式调用 `unshard()` 或注册 forward 方法）。
4. **在分片后创建优化器**，确保它基于 **DTensor 参数**构建（在 `fully_shard` 之后）。
5. **使用分布式检查点 (DCP)** 或分布式状态字典辅助函数进行检查点，不要使用简单的 `torch.save(model.state_dict())`，除非你有意收集为完整张量。

（每条规则在官方 API 文档/教程中都有直接描述；参见参考资料。）

---

## 分步流程

### 0) 版本与环境检查
- 优先使用文档中 FSDP2 和 DCP 最近更新的稳定版 PyTorch。
- 使用 `torchrun --nproc_per_node <gpus_per_node> ...` 并确保 `RANK`、`WORLD_SIZE`、`LOCAL_RANK` 可见。

参考：`references/pytorch_fsdp2_tutorial.md`（启动命令和设置）、`references/pytorch_fully_shard_api.md`（用户约定）。

---

### 1) 初始化分布式并设置设备
最小化的正确模式：
- `dist.init_process_group(backend="nccl")`
- `torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))`
- 可选：创建 `DeviceMesh` 来描述数据并行组

参考：`references/pytorch_device_mesh_tutorial.md`（DeviceMesh 存在的原因及如何管理进程组）。

---

### 2) 在 meta 设备上构建模型（推荐用于超大模型）
对于大模型，在 `meta` 上初始化，应用分片，然后在 GPU 上物化权重：
- `with torch.device("meta"): model = ...`
- 在子模块上应用 `fully_shard(...)`，然后 `fully_shard(model)`
- `model.to_empty(device="cuda")`
- `model.reset_parameters()`（或你的初始化例程）

参考：`references/pytorch_fsdp2_tutorial.md`（迁移指南明确展示了此流程）。

---

### 3) 自底向上应用 `fully_shard()`（包装策略 = "按需应用"）
**不要**只在最顶层模块上调用 `fully_shard`。

推荐的类 Transformer 模型分片模式：
- 遍历模块，`if isinstance(m, TransformerBlock): fully_shard(m, ...)`
- 然后 `fully_shard(model, ...)`

原因：
- `fully_shard` 形成用于集体效率的"参数组"，并排除已被早期调用分组的参数。自底向上可获得更好的重叠和更低的峰值内存。

参考：`references/pytorch_fully_shard_api.md`（自底向上要求及其原因）。

---

### 4) 配置 `reshard_after_forward` 以平衡内存/性能
默认行为：
- `None` 表示对非根模块为 `True`，对根模块为 `False`（良好的默认值）。

经验法则：
- 如果你受内存限制：保持默认或在多个块上强制设为 `True`。
- 如果你受吞吐量限制且内存充裕：考虑让参数保持未分片更长时间（根模块通常为 `False`）。
- 高级用法：使用 `int` 在 forward 后重新分片到更小的 mesh（如节点内），如果它是有意义的除数。

参考：`references/pytorch_fully_shard_api.md`（完整语义）。

---

### 5) 混合精度与卸载（可选但常见）
FSDP2 使用：
- `mp_policy=MixedPrecisionPolicy(param_dtype=..., reduce_dtype=..., output_dtype=..., cast_forward_inputs=...)`
- `offload_policy=CPUOffloadPolicy()` 如果你需要 CPU 卸载

经验法则：
- 在 H100/A100 级 GPU 上从 BF16 参数/归约开始（如果你的模型数值稳定）。
- 保持 `reduce_dtype` 与你的梯度归约预期一致。
- 如果使用 CPU 卸载，需要考虑 PCIe/NVLink 流量和运行时开销。

参考：`references/pytorch_fully_shard_api.md`（MixedPrecisionPolicy / OffloadPolicy 类）。

---

### 6) 优化器、梯度裁剪、梯度累积
- 在分片**之后**创建优化器，使其持有 DTensor 参数。
- 如果你需要梯度累积 / no_sync：
  - 使用 FSDP2 机制（`set_requires_gradient_sync`）而非 FSDP1 的 `no_sync()`。

梯度裁剪：
- 使用 FSDP2 教程中展示的方法（"Gradient Clipping and Optimizer with DTensor"），因为参数/梯度是 DTensor。

参考：`references/pytorch_fsdp2_tutorial.md`。

---

### 7) 检查点：优先使用 DCP 或分布式状态字典辅助函数
两种推荐方法：

**A) 分布式检查点 (DCP) — 最佳默认选择**
- DCP 从多个 rank 并行保存/加载，支持加载时重新分片。
- DCP 产生**多个文件**（通常每个 rank 至少一个）并以"原地"方式运行。

**B) 分布式状态字典辅助函数**
- `get_model_state_dict` / `set_model_state_dict` 配合 `StateDictOptions(full_state_dict=True, cpu_offload=True, broadcast_from_rank0=True, ...)`
- 对于优化器：`get_optimizer_state_dict` / `set_optimizer_state_dict`

避免：
- 使用普通的 `torch.save` 保存 DTensor 状态字典，除非你有意使用 `DTensor.full_tensor()` 转换并仔细管理内存。

参考：
- `references/pytorch_dcp_overview.md`（DCP 行为和注意事项）
- `references/pytorch_dcp_recipe.md` 和 `references/pytorch_dcp_async_recipe.md`（端到端用法）
- `references/pytorch_fsdp2_tutorial.md`（DTensor vs DCP 状态字典流程）
- `references/pytorch_examples_fsdp2.md`（可用的检查点脚本）

---

## 工作流清单（可直接复制）

### 工作流 A：将 FSDP2 改造到现有训练脚本
- [ ] 使用 `torchrun` 启动并初始化进程组。
- [ ] 从 `LOCAL_RANK` 设置 CUDA 设备；如需多维并行则创建 `DeviceMesh`。
- [ ] 构建模型（如需要使用 `meta`），自底向上应用 `fully_shard`，然后 `fully_shard(model)`。
- [ ] 在分片后创建优化器，使其捕获 DTensor 参数。
- [ ] 使用 `model(inputs)` 以运行钩子；使用 `set_requires_gradient_sync` 进行累积。
- [ ] 通过 `torch.distributed.checkpoint` 辅助函数添加 DCP 保存/加载。

参考：`references/pytorch_fsdp2_tutorial.md`、`references/pytorch_fully_shard_api.md`、`references/pytorch_device_mesh_tutorial.md`、`references/pytorch_dcp_recipe.md`。

### 工作流 B：添加 DCP 保存/加载（最小模式）
- [ ] 将状态包装在 `Stateful` 中或通过 `get_state_dict` 组装状态。
- [ ] 从所有 rank 调用 `dcp.save(...)` 到共享路径。
- [ ] 调用 `dcp.load(...)` 并通过 `set_state_dict` 恢复。
- [ ] 在加载到不同 mesh 时验证任何重新分片假设。

参考：`references/pytorch_dcp_recipe.md`。

## 调试清单（智能体应首先检查的内容）

1. **所有 rank 是否在独立 GPU 上？**
   如果不是，验证 `torch.cuda.set_device(LOCAL_RANK)` 和你的 `torchrun` 标志。
2. **你是否意外直接调用了 `forward()`？**
   使用 `model(input)` 或显式 `unshard()` / 注册 forward。
3. **`fully_shard()` 是否自底向上应用？**
   如果只分片了根模块，预期会有更差的内存/性能和可能的混淆。
4. **优化器是否在正确的时机创建？**
   必须在分片*之后*基于 DTensor 参数构建。
5. **检查点路径是否一致？**
   - 如果使用 DCP，不要与临时的 `torch.save` 混用，除非你了解转换方式。
   - 注意 DCP 的 PyTorch 版本兼容性警告。

---

## 常见问题及修复

- **Forward 钩子未运行** → 调用 `model(inputs)`（或显式 `unshard()`）而非 `model.forward(...)`。
- **优化器看到非 DTensor 参数** → 在所有 `fully_shard` 调用之后创建优化器。
- **只分片了根模块** → 在根模块之前自底向上对子模块应用 `fully_shard`。
- **Forward 后内存峰值** → 为更多模块设置 `reshard_after_forward=True`。
- **梯度累积不同步** → 使用 `set_requires_gradient_sync` 而非 FSDP1 的 `no_sync()`。

参考：`references/pytorch_fully_shard_api.md`、`references/pytorch_fsdp2_tutorial.md`。

---

## 最小参考实现大纲（智能体友好）

编码智能体应实现一个包含以下标记块的脚本：

- `init_distributed()`：初始化进程组，设置设备
- `build_model_meta()`：在 meta 上构建模型，应用 `fully_shard`，物化权重
- `build_optimizer()`：在分片后创建优化器
- `train_step()`：使用 `model(inputs)` 和 DTensor 感知模式进行 forward/backward/step
- `checkpoint_save/load()`：DCP 或分布式状态字典辅助函数

具体示例位于 `references/pytorch_examples_fsdp2.md` 和官方教程参考中。

---

## 参考资料
- `references/pytorch_fsdp2_tutorial.md`
- `references/pytorch_fully_shard_api.md`
- `references/pytorch_ddp_notes.md`
- `references/pytorch_fsdp1_api.md`
- `references/pytorch_device_mesh_tutorial.md`
- `references/pytorch_tp_tutorial.md`
- `references/pytorch_dcp_overview.md`
- `references/pytorch_dcp_recipe.md`
- `references/pytorch_dcp_async_recipe.md`
- `references/pytorch_examples_fsdp2.md`
- `references/torchtitan_fsdp_notes.md`（可选，生产环境笔记）
- `references/ray_train_fsdp2_example.md`（可选，集成示例）
