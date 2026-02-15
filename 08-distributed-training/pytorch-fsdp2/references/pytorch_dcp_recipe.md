# 参考：分布式检查点（DCP）入门配方

**来源（官方）：** PyTorch Tutorials recipe — "Getting Started with Distributed Checkpoint (DCP)"
https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html
创建时间：2023年10月2日 • 最后更新：2025年7月10日 • 最后验证：2024年11月5日

## 配方中展示的关键概念
- DCP 并行保存/加载，支持在加载时跨拓扑重新分片。
- 它在 `torch.distributed.checkpoint.state_dict` 下提供辅助函数，用于管理分布式 `state_dict` 的生成/加载。

## 示例结构（高层概述）
- 将应用状态封装在 `Stateful` 对象中，以便 DCP 自动调用 `state_dict()` / `load_state_dict()`
- 使用 `dcp.save(...)` / `dcp.load(...)`
- 使用 `get_state_dict` / `set_state_dict` 辅助函数，在分布式环境中正确获取和应用模型/优化器状态字典

## 智能体实践指导
如果要为 FSDP2 训练脚本添加检查点功能，此配方的模式是最安全的默认选择。
