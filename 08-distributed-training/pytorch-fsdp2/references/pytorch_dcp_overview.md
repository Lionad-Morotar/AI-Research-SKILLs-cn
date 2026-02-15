# 参考：分布式检查点（DCP）概述 (torch.distributed.checkpoint)

**来源（官方）：** PyTorch 文档 — `torch.distributed.checkpoint`
https://docs.pytorch.org/docs/stable/distributed.checkpoint.html
创建时间：2022年11月16日 • 最后更新：2025年10月8日

## DCP 的功能
- 支持从**多个 rank 并行**保存/加载
- 支持**加载时重新分片（resharding）**，允许使用一种集群拓扑保存，以另一种拓扑加载
- 每个检查点生成**多个文件**（通常每个 rank 至少一个）
- "就地"操作：模型首先分配存储空间；DCP 加载到该存储中

## 重要注意事项
- 文档警告：保存的 `state_dict` 在 PyTorch 版本之间**不保证向后兼容性**。
- 进程组使用：如果传入进程组，只有该组中的 rank 应该调用 save/load，且所有张量必须属于该组。

## 学习资源
文档链接到官方的"DCP 入门"和"DCP 异步保存"配方。
