# 参考：分布式检查点（DCP）异步保存配方

**来源（官方）：** PyTorch Tutorials recipe — "Asynchronous Saving with Distributed Checkpoint (DCP)"
https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html
创建时间：2024年7月22日 • 最后更新：2025年9月29日 • 最后验证：2024年11月5日

## 异步检查点带来的变化
- 通过 `torch.distributed.checkpoint.async_save` 将检查点操作移出训练关键路径
- 引入额外的内存开销，因为异步保存首先会将模型状态复制到内部 CPU 缓冲区

## 智能体实践指导
- 当检查点阻塞显著且 CPU 内存有余量时，使用异步保存。
- 如果性能重要，可考虑配方中描述的固定内存（pinned memory）策略。
