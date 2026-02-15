# 参考：完全分片数据并行 (FSDP2) 入门教程

**来源（官方）：** PyTorch 教程 — "Getting Started with Fully Sharded Data Parallel (FSDP2)"
https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html
创建：2022年3月17日 • 最后更新：2025年9月2日 • 最后验证：2024年11月5日

## 教程重点内容

### FSDP2 与 DDP 和 FSDP1 的区别
- FSDP 分片 **参数、梯度和优化器状态**；参数在前向/反向传播时进行全聚合（all-gather），梯度计算时进行归约散射（reduce-scatter）。
- 与 FSDP1 相比，FSDP2：
  - 使用 **DTensor 按参数分片**（更直接的操作；分片状态字典）
  - 改进内存管理，实现更确定的内存行为
  - 支持自定义全聚合的扩展点（如 float8/NF4 用例）

### 模型初始化流程（meta 设备模式）
教程的迁移部分展示了一个典型模式：
- 在 `meta` 设备上初始化模型
- 对目标层应用 `fully_shard`（通过显式调用表达分片策略）
- 对根模块应用 `fully_shard`
- 通过 `to_empty(device="cuda")` 实例化权重，然后调用 `reset_parameters()`

### 状态字典工作流
教程描述了两种主要方式：

**A) DTensor API（手动方式）**
- 加载：使用 `distribute_tensor(full_tensor, meta_param.device_mesh, meta_param.placements)` 然后调用 `model.load_state_dict(..., assign=True)`
- 保存：调用 `DTensor.full_tensor()` 进行全聚合；可选择在 rank0 上卸载到 CPU 以避免 GPU 内存峰值

**B) DCP 分布式状态字典辅助工具（推荐，无需自定义处理时使用）**
- 加载：`set_model_state_dict(..., StateDictOptions(full_state_dict=True, broadcast_from_rank0=True))`
- 保存：`get_model_state_dict(..., StateDictOptions(full_state_dict=True, cpu_offload=True))`
- 参考 `pytorch/examples` 了解使用 `set_optimizer_state_dict` / `get_optimizer_state_dict` 进行优化器状态字典保存/加载的方法

### 迁移指南映射
教程明确将 FSDP1 概念映射到 FSDP2：
- `sharding_strategy` ↔ `reshard_after_forward`（HYBRID 使用 2D mesh）
- `cpu_offload` ↔ `offload_policy`（`CPUOffloadPolicy`）
- `no_sync()` ↔ `set_requires_gradient_sync`
- `sync_module_states` 迁移到 DCP 从 rank0 广播的流程

## 对智能体的实用建议
- 通过 **显式对选定的子模块应用 `fully_shard`** 来表达包装策略。
- 除非必须与第三方格式互操作，否则使用 DCP API 进行灵活的检查点和重新分片。
