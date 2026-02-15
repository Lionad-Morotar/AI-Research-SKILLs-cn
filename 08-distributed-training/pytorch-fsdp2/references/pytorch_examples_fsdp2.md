# 参考：官方 `pytorch/examples` FSDP2 脚本

**来源（官方，代码）：**
- `pytorch/examples` 仓库：https://github.com/pytorch/examples
- FSDP2 检查点示例：https://github.com/pytorch/examples/blob/main/distributed/FSDP2/checkpoint.py

## 重要意义
FSDP2 教程明确指向 `pytorch/examples` 中的端到端脚本，特别是：
- 使用 DCP state-dict 辅助函数保存/加载优化器状态字典
- 可运行的命令行和最小脚手架

## 智能体应如何使用
- 优先从这些脚本复制模式，而不是发明新的检查点逻辑。
- 保持脚本结构（初始化分布式、构建模型、分片、优化器、训练循环、保存/加载）类似，以便调试。
