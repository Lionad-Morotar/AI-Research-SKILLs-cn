# 参考：完全分片数据并行 (FSDP1) API

**来源（官方）：** PyTorch 文档 — "Fully Sharded Data Parallel"
https://docs.pytorch.org/docs/stable/fsdp.html
最后访问：2026年1月30日

## 关键要点（根据 API 文档改写）
- `torch.distributed.fsdp.FullyShardedDataParallel` 是原始的 FSDP 包装器，用于在数据并行工作进程之间分片模块参数。
