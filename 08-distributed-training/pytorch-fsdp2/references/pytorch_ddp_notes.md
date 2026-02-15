# 参考：分布式数据并行（DDP）笔记

**来源（官方）：** PyTorch 文档 — "Distributed Data Parallel"
https://docs.pytorch.org/docs/stable/notes/ddp.html
最后访问：2026年1月30日

## 要点（摘自笔记）
- DDP 是 PyTorch 用于分布式数据并行训练的标准封装器。
- 典型用法包括初始化进程组、使用 `DistributedDataParallel` 封装模型，然后正常训练。
