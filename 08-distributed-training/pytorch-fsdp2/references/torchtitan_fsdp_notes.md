# 参考：TorchTitan 关于 FSDP/FSDP2 的笔记（面向生产）

**来源（半官方，PyTorch 组织）：** TorchTitan — FSDP 文档
https://github.com/pytorch/torchtitan/blob/main/docs/fsdp.md

## 收录原因
TorchTitan 是 PyTorch 面向大规模大语言模型训练的参考技术栈。其 FSDP 文档通常包含关于以下方面的实用指导：
- 配置选择（如分片策略与内存/性能的权衡）
- 大型系统中的检查点工作流
- 与其他并行方式的组合

## 智能体指南
将 TorchTitan 视为"生产环境中如何实践"的补充材料，与 API 文档/教程配合使用。在语义问题上始终以官方 API 文档为准。
