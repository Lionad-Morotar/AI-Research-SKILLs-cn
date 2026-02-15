# 参考：张量并行 (TP) 教程（及其与 FSDP 的组合）

**来源（官方）：** PyTorch 教程 — "Large Scale Transformer model training with Tensor Parallel (TP)"
https://docs.pytorch.org/tutorials/intermediate/TP_tutorial.html
创建：2024年4月19日 • 最后更新：2025年7月18日 • 最后验证：2024年11月5日

## 关键组合模式：TP 节点内 + FSDP 节点间
教程推荐：
- 在快速节点内网络（如 NVLink）上运行 TP。
- 跨节点（节点间）运行 FSDP。

它展示了一个 **2D DeviceMesh** 模式和切片方式：
- `mesh_2d = init_device_mesh("cuda", (dp, tp))`
- `tp_mesh = mesh_2d["tp"]` 和 `dp_mesh = mesh_2d["dp"]`
- 使用 `parallelize_module(..., tp_mesh, ...)` 应用 TP
- 使用 `fully_shard(..., mesh=dp_mesh, ...)` 应用 FSDP2

## 智能体实用指南
如果用户已经在使用 TP：
- 确保 FSDP2 的 `mesh` 仅包含 DP 维度（通常是节点间）。
- 将 TP 维度留给 `torch.distributed.tensor.parallel` 处理。
